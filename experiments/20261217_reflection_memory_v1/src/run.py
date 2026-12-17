"""Run a prespecified CPU synthetic screen plus independent price arithmetic."""

import argparse
import copy
import hashlib
import io
import json
import time
from pathlib import Path

import numpy as np
import torch

from .lift import Screen
from .market import ROOT, digest, screen, matched_clock
from .synthetic import train_batch, test_sets
from .score import assess, decide

WEIGHTS = (0.1, 0.25, 0.5, 1.0, 1.0, 1.0)
STEPS = 400
BATCH = 16
EPISODES = 384


def fingerprint(m):
    h = hashlib.sha256()
    for k, v in m.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().numpy().tobytes())
    return h.hexdigest()


def audit(m, losses):
    p = list(m.memory.parameters())
    g = torch.stack(
        [
            torch.cat(
                [v.flatten() for v in torch.autograd.grad(term, p, retain_graph=True)]
            )
            for term in losses
        ]
    )
    g = g * g.new_tensor(WEIGHTS)[:, None]
    norm = g.norm(dim=1)
    if not torch.isfinite(g).all() or (norm <= 0).any():
        raise ValueError("an encoder gradient is invalid")
    h = g / norm[:, None]
    return dict(
        weighted=norm.tolist(),
        cosine=(h @ h.T).tolist(),
        ratio=float(g.sum(0).norm() / norm.sum()),
    )


def trial(init, seed, kind, sets, folder):
    m = copy.deepcopy(init)
    initial = fingerprint(m)
    optim = torch.optim.AdamW(
        m.parameters(), lr=0.002, weight_decay=0.01, foreach=False
    )
    rng = np.random.default_rng(8870)
    log = []
    checks = []
    stream = hashlib.sha256()
    start = time.perf_counter()
    for step in range(STEPS):
        prev, x, choose, shared, noise = train_batch(rng, BATCH)
        for item in (prev, x, choose, shared, noise):
            stream.update(item.numpy().tobytes())
        shared = torch.zeros_like(shared)
        optim.zero_grad(set_to_none=True)
        losses = m.losses(prev, x, choose, shared, noise)
        if not torch.isfinite(losses).all():
            raise ArithmeticError("nonfinite losses")
        if step in (0, 199, STEPS - 1):
            checks.append(dict(step=step + 1, **audit(m, losses)))
        (losses @ losses.new_tensor(WEIGHTS)).backward()
        grad = torch.nn.utils.clip_grad_norm_(
            m.parameters(), 1.0, error_if_nonfinite=True
        )
        optim.step()
        log.append([*losses.detach().tolist(), float(grad)])
    took = time.perf_counter() - start
    # Clean re-instantiation with an in-memory, self-produced state.
    buffer = io.BytesIO()
    torch.save(m.state_dict(), buffer)
    buffer.seek(0)
    fresh = Screen(kind == "equivariant")
    fresh.load_state_dict(torch.load(buffer, map_location="cpu", weights_only=True))
    if fingerprint(m) != fingerprint(fresh):
        raise ValueError("restore")
    results, errors = assess(fresh.memory, sets)
    log = np.array(log)
    np.save(folder / f"{kind}-{seed}-trace.npy", log, allow_pickle=False)
    return results, dict(
        init=initial,
        final=fingerprint(m),
        exposure=stream.hexdigest(),
        first32=log[:32].mean(0).tolist(),
        last32=log[-32:].mean(0).tolist(),
        clipped=float(np.mean(log[:, -1] > 1.0)),
        audits=checks,
        inverse=errors,
        seconds=took,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    if not args.run.isalnum():
        raise ValueError("run ID")
    if np.__version__ != "2.3.3" or torch.__version__.split("+")[0] != "2.8.0":
        raise ValueError("dependencies")
    release = json.loads((ROOT / "release.json").read_text())
    for name, h in release["files"].items():
        if digest(ROOT / name) != h:
            raise ValueError(name)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    out = ROOT / "runs" / args.run
    out.mkdir(parents=True, exist_ok=False)
    # Nothing returned by market arithmetic is used to fit or score the network.
    market = screen(args.cache)
    market["same_clock"] = matched_clock(args.cache)
    print("Market, arithmetic only", market, flush=True)
    sets = list(test_sets(EPISODES))
    data, logs = {}, {}
    inverse_ok = True
    for seed in (42, 43):
        torch.manual_seed(seed)
        base = Screen()
        row, info = assess(base.memory, sets, True)
        results = {"initial": row}
        runs = {"zero": info}
        for kind in ("plain", "equivariant"):
            if kind == "equivariant":
                variant = Screen(True)
                variant.load_state_dict(base.state_dict())
                eq, eq_info = assess(variant.memory, sets)
                results["eq_init"] = eq
                runs["eq_zero"] = eq_info
            else:
                variant = base
            scores, meta = trial(variant, seed, kind, sets, out)
            if meta["init"] != fingerprint(base):
                raise ValueError("initial identity")
            results[kind] = scores
            runs[kind] = meta
            print(seed, kind, "finished", round(meta["seconds"], 1), "s", flush=True)
        if runs["plain"]["exposure"] != runs["equivariant"]["exposure"]:
            raise ValueError("exposure")
        expected = json.loads((ROOT / "configs/lineage.json").read_text())[
            "same_control"
        ][str(seed)]
        if any(
            runs["plain"][key] != expected[key] for key in ("init", "exposure", "final")
        ):
            raise ValueError("historical replay")
        for item in (
            info,
            runs["eq_zero"],
            runs["plain"]["inverse"],
            runs["equivariant"]["inverse"],
        ):
            inverse_ok &= (
                item["max_abs_log_bp"] < 1e-8 and item["max_abs_price_error"] < 1e-6
            )
        inverse_ok &= all(
            report["reflection_error"] < 1.0e-9
            for report in (eq_info, runs["equivariant"]["inverse"])
        )
        data[seed] = results
        logs[seed] = runs
        np.savez_compressed(
            out / f"scores-{seed}.npz",
            **{f"{k}_{j}": a for k, r in results.items() for j, a in r.items()},
        )
    verdict = decide(data, market)
    verdict["inverse_ok"] = inverse_ok
    verdict["recommend_cuda"] = bool(
        inverse_ok and verdict["market_support"] and verdict["qualified"]
    )
    report = dict(
        release=digest(ROOT / "release.json"),
        params=sum(p.numel() for p in base.parameters()),
        memory_params=sum(p.numel() for p in base.memory.parameters()),
        episodes_per_task=EPISODES,
        steps=STEPS,
        batch=BATCH,
        weights=WEIGHTS,
        market=market,
        logs=logs,
        verdict=verdict,
        files={p.name: digest(p) for p in sorted(out.glob("*.np*"))},
    )
    (out / "results.json").write_text(
        json.dumps(report, allow_nan=False, indent=2) + "\n"
    )
    print(json.dumps(verdict, allow_nan=False))


if __name__ == "__main__":
    main()
