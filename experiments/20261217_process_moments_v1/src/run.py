"""CPU-only synthetic comparisons, no parameter of this program can load markets."""

import argparse
import hashlib
import json
import io
import time
from pathlib import Path
import numpy as np
import torch
from .sequence import Learner, WEIGHTS
from .synthetic import train_batch
from .questions import frames
from .probe import tasks, probe, check, interval, comparison

ROOT = Path(__file__).resolve().parents[1]
STEPS = 224
BATCH = 4
LARGE = dict(d=256, heads=8, depth=4)


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def identity(m):
    h = hashlib.sha256()
    for k, v in m.named_parameters():
        h.update(k.encode())
        h.update(v.detach().numpy().tobytes())
    return h.hexdigest()


def start():
    if np.__version__ != "2.3.3" or torch.__version__.split("+")[0] != "2.8.0":
        raise ValueError("version")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(3)
    manifest = ROOT / "release.json"
    for name, want in json.loads(manifest.read_text())["files"].items():
        if sha(ROOT / name) != want:
            raise ValueError(name)
    return sha(manifest)


def counts(m):
    return dict(
        total=sum(p.numel() for p in m.parameters()),
        layers=sum(p.numel() for k, p in m.named_parameters() if ".body." in k),
        timing=sum(
            p.numel()
            for k, p in m.named_parameters()
            if ".body." in k and ".ff." not in k and ".norm." not in k
        ),
        price=sum(p.numel() for p in m.correction.parameters()),
    )


def batch(rng, n):
    old, x, c, _, noise = train_batch(rng, n)
    return old, x, c, noise


def step(m, opt, items, audit):
    opt.zero_grad(set_to_none=True)
    losses = m.losses(*items)
    log = {}
    if audit:
        params = [p for k, p in m.memory.named_parameters() if ".body." in k]
        grad = []
        for term in losses:
            row = torch.autograd.grad(term, params, retain_graph=True)
            grad.append(torch.cat([u.flatten() for u in row]))
        grad = torch.stack(grad)
        norms = grad.norm(dim=1)
        if not torch.isfinite(norms).all() or not (norms > 0).all():
            raise ArithmeticError("missing gradient")
        normalized = grad / norms[:, None]
        log = dict(
            trunk_norm=norms.tolist(), cosine=(normalized @ normalized.T).tolist()
        )
    obj = losses @ losses.new_tensor(WEIGHTS)
    if not torch.isfinite(obj):
        raise ArithmeticError("objective")
    obj.backward()
    norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
    if audit:
        visits = {
            k: float(p.grad.norm())
            for k, p in m.memory.named_parameters()
            if ".proj.weight" in k and ".body." in k
        }
        if len(visits) != len(m.memory.f.body) * 2 or min(visits.values()) <= 0:
            raise ArithmeticError("time layers")
        log["time_gradient"] = visits
    opt.step()
    return [*losses.detach().tolist(), float(norm)], log


def recovered(m, kwargs):
    h = identity(m)
    data = io.BytesIO()
    torch.save(m.state_dict(), data)
    data.seek(0)
    fresh = Learner(**kwargs)
    fresh.load_state_dict(torch.load(data, weights_only=True, map_location="cpu"))
    if identity(fresh) != h:
        raise ValueError("reload")
    return fresh.memory.eval()


def run_seed(seed, folder):
    start()
    binding = json.loads((ROOT / "configs/lineage.json").read_text())["replay"][
        str(seed)
    ]
    context = tasks(881237, 128), tasks(642379, 256)
    support = dict(frames(513788, 32))
    test = dict(frames(510369, 160))
    clean = train_batch(np.random.default_rng(10563), 128)[1].numpy()
    direct, answers = comparison(None, support, test)
    rows = {}
    for case, shuffle, spread in [
        ("old", False, False),
        ("control", True, False),
        ("combined", False, True),
        ("combined_control", True, True),
    ]:
        torch.manual_seed(seed)
        kwargs = dict(shuffle=shuffle, with_spread=spread)
        m = Learner(**kwargs)
        init = identity(m)
        expected = binding["permuted" if shuffle else "ordered"]
        assert init == expected["init"]
        if not shuffle and not spread:
            original = check(m.memory, (clean,))
            answers["zero_context"] = probe(m.memory, *context)
            z, r = comparison(m.memory, support, test)
            direct["zero"] = z
            answers["zero"] = r["both"]
        rng = np.random.default_rng(189114)
        opt = torch.optim.AdamW(
            m.parameters(), lr=0.0015, weight_decay=0.01, foreach=False
        )
        h = hashlib.sha256()
        trace = []
        audits = []
        t = time.perf_counter()
        for i in range(STEPS):
            items = batch(rng, BATCH)
            for v in items:
                h.update(v.numpy().tobytes())
            line, rep = step(m, opt, items, i in (0, STEPS // 2 - 1, STEPS - 1))
            trace.append(line)
            if rep:
                audits.append(rep)
        elapsed = time.perf_counter() - t
        if h.hexdigest() != expected["exposure"] or (
            not spread and identity(m) != expected["final"]
        ):
            raise ValueError("mismatched stream or failed replay")
        model = recovered(m, kwargs)
        print(seed, case, "updates verified", flush=True)
        answers[case + "_trace"] = np.array(trace)
        scores, r = comparison(model, support, test)
        for k in r:
            answers[case + "_" + k] = r[k]
        answers[case + "_context"], answers[case + "_rolling"] = probe(
            model, *context, rolling=True
        )
        rows[case] = dict(
            accuracy=scores,
            seconds=elapsed,
            init=init,
            final=identity(m),
            exposure=h.hexdigest(),
            audit=audits,
            original=original,
            readback=check(model, (clean,)),
        )
    summary = {}
    for arm, control in [("old", "control"), ("combined", "combined_control")]:
        case = rows[arm]
        ctx = answers[arm + "_context"]
        delta = {
            k: interval(ctx[0] - answers[k + "_context"][0]) for k in ["zero", control]
        }
        cond = case["accuracy"]["both"]
        fixed_read = answers[arm + "_mean"]
        both = answers[arm + "_both"]
        results = dict(
            above=float(ctx[0].mean()) >= 0.65,
            learning=all(v[0] >= 0.05 and v[1] > 0 for v in delta.values()),
            price=case["readback"]["read_path_mae"] < 0.5 * original["read_path_mae"],
            transfer=min(cond["scores"]) >= 0.35,
            independent=cond["independent"] >= 0.35,
        )
        summary[arm] = dict(
            context=ctx.mean(1).tolist(),
            checks=results,
            passed=all(results.values()),
            context_gain=delta,
            reading_gain=interval(both[1] - fixed_read[1]),
            independent_gain=interval((both[1] - fixed_read[1])[1::2]),
            volatility_vs_zero=interval(both[1] - answers["zero"][1]),
        )
    gain = interval(answers["combined_both"][1] - answers["old_both"][1])
    summary["training_gain"] = gain
    summary["eligible_for_extra_training"] = (
        summary["combined"]["passed"] and gain[0] >= 0.05 and gain[1] > 0
    )
    f = folder / f"seed-{seed}.npz"
    np.savez_compressed(f, **answers)
    return dict(
        seed=seed, arms=rows, reference=direct, summary=summary, raw_sha256=sha(f)
    )


def main():
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp

    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    name = p.parse_args().run
    if not name.isalnum():
        raise ValueError(name)
    fingerprint = start()
    folder = ROOT / "runs" / name
    folder.mkdir(exist_ok=False, parents=True)
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context("spawn")) as ex:
        fs = [ex.submit(run_seed, i, folder) for i in (46, 47)]
        data = [f.result() for f in fs]
    read = all(
        t["summary"]["old"]["passed"]
        and t["summary"]["old"]["reading_gain"][0] >= 0.05
        and t["summary"]["old"]["reading_gain"][1] > 0
        for t in data
    )
    train = all(t["summary"]["eligible_for_extra_training"] for t in data)
    result = dict(
        release=fingerprint,
        seeds=data,
        readout_supported=read,
        training_supported=train,
        synthetic=True,
    )
    (folder / "results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print("new readout", read, "additional training", train, flush=True)


if __name__ == "__main__":
    main()
