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
STEPS = 384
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
    return (
        old,
        x,
        c,
        torch.cat((noise, torch.from_numpy(rng.normal(size=noise.shape))), -1),
    )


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


def large():
    torch.manual_seed(194527)
    m = Learner(**LARGE)
    inputs = batch(np.random.default_rng(90337), 2)
    weights = counts(m.memory)
    opt = torch.optim.AdamW(m.parameters(), lr=2.0e-4, foreach=False)
    values, audit = step(m, opt, inputs, True)
    post = recovered(m, LARGE)
    return dict(
        parameters=weights,
        losses=values,
        audit=audit,
        after=check(post, tasks(8834001, 8)),
    )


def run_seed(seed, folder):
    start()
    context = tasks(720264, 128), tasks(720265, 256)
    bank = dict(frames(720266, 32))
    test = dict(frames(720267, 160))
    clean = train_batch(np.random.default_rng(720268), 128)[1].numpy()
    records, answers = {}, {}
    fixed, answers["fixed"] = comparison(None, bank, test)

    def read(name, net):
        score, answers[name] = comparison(net, bank, test)
        ctx, rolling = probe(net, *context, rolling=True)
        answers[name + "_context"], answers[name + "_rolling"] = ctx, rolling
        records[name] = dict(
            transfer=score,
            context=ctx.mean(1).tolist(),
            stable=float(np.mean((rolling[:, :, 0, :] == 1).all(-1))),
            switch=float(np.mean(np.ptp(rolling[:, :, 0, :], -1) > 0)),
        )

    for k in ["ordered", "permuted"]:
        torch.manual_seed(seed)
        options = dict(shuffle=k == "permuted")
        model = Learner(**options)
        initial = identity(model)
        if k == "ordered":
            ref = check(model.memory, (clean,))
            read("zero", model.memory)
        opt = torch.optim.AdamW(
            model.parameters(), lr=0.0015, weight_decay=0.01, foreach=False
        )
        rng = np.random.default_rng(720269)
        audit = []
        history = []
        h = hashlib.sha256()
        t = time.perf_counter()
        for i in range(STEPS):
            items = batch(rng, BATCH)
            for v in items:
                h.update(v.numpy().tobytes())
            values, d = step(model, opt, items, i in (0, STEPS // 2 - 1, STEPS - 1))
            history.append(values)
            if d:
                audit.append(d)
        elapsed = time.perf_counter() - t
        net = recovered(model, options)
        read(k, net)
        records[k].update(
            price=check(net, (clean,)),
            initial=initial,
            final=identity(model),
            exposure=h.hexdigest(),
            audit=audit,
            seconds=elapsed,
        )
        answers[k + "_trace"] = np.array(history)
        print(seed, k, "verified", flush=True)
        if k == "ordered":
            net.filter_only = True
            read("filter", net)
    ordered = records["ordered"]
    for name in ("initial", "exposure"):
        if ordered[name] != records["permuted"][name]:
            raise ValueError("not paired")
    changes = {
        k: [
            interval(x - y)
            for x, y in zip(
                answers["ordered_context"], answers[k + "_context"], strict=True
            )
        ]
        for k in ["zero", "permuted", "filter"]
    }
    spread = {
        k: interval(answers["ordered"][1, 1::2] - answers[k][1, 1::2])
        for k in ["zero", "permuted", "filter", "fixed"]
    }
    tests = dict(
        context=ordered["context"][0] >= 0.65 and ordered["context"][1] >= 0.60,
        gain=all(
            v[0] >= 0.05 and v[1] > 0 for k in ["zero", "permuted"] for v in changes[k]
        ),
        transfer=min(ordered["transfer"]["scores"]) >= 0.35
        and ordered["transfer"]["independent"] >= 0.35,
        price=ordered["price"]["read_path_mae"] < 0.5 * ref["read_path_mae"],
    )
    f = folder / f"seed-{seed}.npz"
    np.savez_compressed(f, **answers)
    return dict(
        seed=seed,
        fixed=fixed,
        ref=ref,
        records=records,
        changes=changes,
        spread=spread,
        tests=tests,
        passed=all(tests.values()),
        raw_sha256=sha(f),
    )


def main():
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp

    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    name = parser.parse_args().run
    if not name.isalnum():
        raise ValueError("run")
    digest = start()
    folder = ROOT / "runs" / name
    folder.mkdir(exist_ok=False, parents=True)
    full = large()
    print("full model verified", full["parameters"], flush=True)
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context("spawn")) as pool:
        fs = [pool.submit(run_seed, seed, folder) for seed in (48, 49)]
        data = [f.result() for f in fs]
    result = dict(
        release=digest,
        large=full,
        seeds=data,
        synthetic=True,
        passed=all(d["passed"] for d in data),
    )
    (folder / "results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print("Screen", result["passed"])


if __name__ == "__main__":
    main()
