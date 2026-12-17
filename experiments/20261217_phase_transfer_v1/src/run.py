"""Prospective paired rerun over 16 window phases. No real prices are passed through a network."""

import argparse
import copy
import hashlib
import io
import json
import time
import numpy as np
import torch

from .market import ROOT, digest
from .lift import Screen
from .replay import trial, fingerprint, WEIGHTS
from .synthetic import train_batch
from .temporal import Temporal, Cascade, order_loss
from .panel import phase_cases, local_score, phase_controls, intervened, by_episode
from .questions import frames
from .retain import evaluate, values, stats, quote_check

ARMS = {
    "no_path": ("local", 32, 0.0),
    "local": ("local", 32, 4.0),
    "wide_local": ("local", 352, 4.0),
    "wide_multi": ("multi", 352, 4.0),
}
STEPS = 240
BATCH = 4


def audit(terms, extra):
    params = list(extra.parameters())
    g = torch.stack(
        [
            torch.cat(
                [
                    t.flatten()
                    for t in torch.autograd.grad(term, params, retain_graph=True)
                ]
            )
            for term in terms
        ]
    )
    norms = g.norm(dim=1)
    if not torch.isfinite(g).all() or (norms <= 0).any():
        raise ValueError("broken gradient")
    unit = g / norms[:, None]
    sensitivity = torch.autograd.grad(terms[-1], extra.qk.weight, retain_graph=True)[
        0
    ].norm()
    if sensitivity <= 0:
        raise ValueError("attention receives no price-path signal")
    return dict(
        norms=norms.tolist(),
        path_qk=float(sensitivity),
        path_cosine=(unit @ unit[-1]).tolist(),
    )


def fit(frozen, extra, weight, seed):
    m = copy.deepcopy(frozen).requires_grad_(False)
    m.memory = Cascade(m.memory, extra)
    init = fingerprint(extra)
    opt = torch.optim.AdamW(
        extra.parameters(), lr=0.002, weight_decay=0.01, foreach=False
    )
    rng = np.random.default_rng(427562)
    stream = hashlib.sha256()
    history = []
    checks = []
    start = time.perf_counter()
    for i in range(STEPS):
        items = list(train_batch(rng, BATCH))
        items[3].fill_(False)
        for x in items:
            stream.update(x.numpy().tobytes())
        opt.zero_grad(set_to_none=True)
        six, z = m.losses(*items, also_state=True)
        terms = torch.cat([six, order_loss(z, items[1]).reshape(1)])
        if i in (0, STEPS // 2 - 1, STEPS - 1):
            checks.append(audit(terms, extra))
        loss = terms @ terms.new_tensor([*WEIGHTS, weight])
        if not torch.isfinite(loss):
            raise ValueError("nonfinite loss")
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(
            extra.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        history.append([*terms.detach().tolist(), float(grad)])
    took = time.perf_counter() - start
    # Only the new shear was updated. Reload without reusing any activations.
    if fingerprint(m.memory.base) != fingerprint(frozen.memory):
        raise ValueError("old weights changed")
    buf = io.BytesIO()
    torch.save(extra.state_dict(), buf)
    buf.seek(0)
    fresh = Temporal(extra.kind, extra.out[0].out_features)
    fresh.load_state_dict(torch.load(buf, weights_only=True, map_location="cpu"))
    if fingerprint(fresh) != fingerprint(extra):
        raise ValueError("extension fingerprint")
    return (
        Cascade(frozen.memory, fresh).eval(),
        np.array(history),
        dict(
            seed=seed,
            init=init,
            final=fingerprint(fresh),
            exposure=stream.hexdigest(),
            steps=STEPS,
            seconds=took,
            audits=checks,
        ),
    )


@torch.no_grad()
def test_local(model, cases):
    x, ix, y = cases
    x = x.reshape(-1, 512, 4)
    chunks = []
    for i in range(0, len(x), 32):
        v = torch.from_numpy(x[i : i + 32])
        z = model(v)
        stored = (
            np.frombuffer(z.numpy().tobytes(), dtype="<f8").copy().reshape(-1, 2048)
        )
        diff = (model.inverse(torch.from_numpy(stored)) - v).abs()
        if not torch.isfinite(diff).all() or diff.max() >= 1e-8:
            raise ValueError("local inverse")
        chunks.append(stored)
    return local_score(np.concatenate(chunks), ix, y)


def exam(model, cases, support, real):
    memory = model.eval()
    local = test_local(memory, cases)
    before = time.perf_counter()
    log = evaluate(support, real, memory)["model"]
    elapsed = time.perf_counter() - before
    curve = values(log)
    return dict(local=local, conditional=curve, direct=values(log, False)), dict(
        parameters=sum(x.numel() for x in memory.parameters()),
        eval_seconds=elapsed,
        short=local.mean(1).tolist(),
        history=stats(log),
        price=quote_check(memory, real),
        swaps=intervened(memory),
    )


def compare(scores):
    base = scores["previous"]["conditional"]
    table = {}
    for arm in ARMS:
        c = scores[arm]["conditional"]
        d = c.mean(1) - base.mean(1)
        joint = float(c[:2].prod(0).mean() - base[:2].prod(0).mean())
        y = scores[arm]["local"][0]
        diffs = {k: y - scores[k]["local"][0] for k in scores}
        diffs.update(own_zero=y - scores[arm]["zero"][0], hit=y)
        estimates = {k: by_episode(v) for k, v in diffs.items()}
        guards = bool(
            d.min() >= -0.05
            and joint >= -0.05
            and d[:2].mean() >= -0.03
            and c[1, 1::2].mean() >= 0.75
        )
        gate = bool(
            guards
            and y.mean() >= 0.65
            and estimates["hit"]["crossing"][1] > 0.5
            and all(
                estimates[k]["overall"][0] >= 0.05 and estimates[k]["overall"][1] > 0
                for k in ("previous", "own_zero")
            )
        )
        table[arm] = dict(
            difference=d.tolist(),
            both_change=joint,
            estimates=estimates,
            protect=guards,
            passed=gate,
        )
    return table


def decide(rows):
    def better(a, b, margin):
        return all(
            t[a]["estimates"][b]["overall"][0] >= margin
            and t[a]["estimates"][b]["overall"][1] > 0
            for t in rows.values()
        )

    ok = [
        a
        for a in ("local", "wide_local", "wide_multi")
        if all(t[a]["passed"] for t in rows.values())
    ]
    return dict(
        qualified=ok,
        local_and_path="local" in ok and better("local", "no_path", 0.05),
        width="wide_local" in ok and better("wide_local", "local", 0.02),
        scales_at_width="wide_multi" in ok and better("wide_multi", "wide_local", 0.02),
    )


def start():
    if torch.__version__.split("+")[0] != "2.8.0" or np.__version__ != "2.3.3":
        raise ValueError("version")
    for f, h in json.loads((ROOT / "release.json").read_text())["files"].items():
        if digest(ROOT / f) != h:
            raise ValueError(f)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)


def worker(folder, seed):
    start()
    torch.manual_seed(seed)
    parent, replay = trial(Screen("centered"), "base", folder, seed)
    print("Fresh centered", seed, flush=True)
    cases = phase_cases()
    support = dict(frames(814503, 32))
    held = dict(frames(814504, 128))
    data, info = exam(parent.memory, cases, support, held)
    score = {"previous": data}
    logs = {"previous": dict(**info, base=replay)}
    if seed == 44:
        fixed = phase_controls(cases)
        np.savez_compressed(folder / "fixed.npz", local=fixed)
    for name, (kind, width, w) in ARMS.items():
        torch.manual_seed(seed + 1700)
        extra = Temporal(kind, width)
        zero = test_local(Cascade(parent.memory, extra), cases)
        m, trace, fitlog = fit(parent, extra, w, seed)
        np.save(folder / f"{name}-{seed}.npy", trace, allow_pickle=False)
        data, summary = exam(m, cases, support, held)
        score[name] = dict(**data, zero=zero)
        logs[name] = dict(**summary, fit=fitlog)
        print("Done", name, seed, round(fitlog["seconds"], 2), "s", flush=True)
    for k, h in [("no_path", "local"), ("wide_multi", "wide_local")]:
        if logs[k]["fit"]["init"] != logs[h]["fit"]["init"]:
            raise ValueError("init")
    if not np.array_equal(score["no_path"]["zero"], score["local"]["zero"]):
        raise ValueError("unpaired initial predictions")
    np.savez_compressed(
        folder / f"cases-{seed}.npz",
        **{f"{k}_{n}": a for k, o in score.items() for n, a in o.items()},
    )
    return logs, compare(score)


def main():
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp

    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    name = parser.parse_args().run
    if not name.isalnum():
        raise ValueError("name")
    start()
    folder = ROOT / "runs" / name
    folder.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context("spawn")) as ex:
        jobs = {s: ex.submit(worker, folder, s) for s in (44, 45)}
        data = {s: f.result() for s, f in jobs.items()}
    logs = {s: v[0] for s, v in data.items()}
    rows = {s: v[1] for s, v in data.items()}
    if (
        len({ls[a]["fit"]["exposure"] for ls in logs.values() for a in ARMS}) != 1
        or len({ls["previous"]["base"]["exposure"] for ls in logs.values()}) != 1
    ):
        raise ValueError("stream")
    fixed = np.load(folder / "fixed.npz")["local"]
    results = dict(
        release=digest(ROOT / "release.json"),
        synthetic=True,
        seeds=[44, 45],
        episodes=160,
        phases=16,
        steps=STEPS,
        batch=BATCH,
        controls=[by_episode(x) for x in fixed],
        logs=logs,
        comparisons=rows,
        decision=decide(rows),
        files={p.name: digest(p) for p in sorted(folder.glob("*.np*"))},
    )
    (folder / "results.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    print(results["decision"], flush=True)


if __name__ == "__main__":
    main()
