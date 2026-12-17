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
from .probe import tasks, probe, retrieve, check, interval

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


def one(seed, folder):
    support = tasks(379774, 128)
    clean = train_batch(np.random.default_rng(411337), 128)[1].numpy()
    test = tasks(330917, 256)
    bank = dict(frames(614012, 32))
    held = dict(frames(614013, 96))
    results = {}
    arrays = {}
    controls, reference = retrieve(None, bank, held)
    arrays["fixed_retrieval"] = controls
    for name in ("ordered", "permuted"):
        torch.manual_seed(seed)
        kwargs = dict(shuffle=name == "permuted")
        m = Learner(**kwargs)
        init = identity(m)
        arrays[name + "_zero"] = probe(m.memory, support, test)
        original = check(m.memory, (clean,))
        opt = torch.optim.AdamW(
            m.parameters(), lr=0.0015, weight_decay=0.01, foreach=False
        )
        h = hashlib.sha256()
        rng = np.random.default_rng(189114)
        start_at = time.perf_counter()
        rows = []
        audits = []
        for i in range(STEPS):
            items = batch(rng, BATCH)
            for v in items:
                h.update(v.numpy().tobytes())
            line, report = step(m, opt, items, i in (0, STEPS // 2 - 1, STEPS - 1))
            rows.append(line)
            if report:
                audits.append(dict(step=i + 1, **report))
            if (i + 1) % 56 == 0:
                print(seed, name, i + 1, flush=True)
        elapsed = time.perf_counter() - start_at
        final = recovered(m, kwargs)
        arrays[name + "_learned"], arrays[name + "_rolling"] = probe(
            final, support, test, rolling=True
        )
        arrays[name + "_answers"], other = retrieve(final, bank, held)
        arrays[name + "_trace"] = np.array(rows)
        results[name] = dict(
            parameters=counts(final),
            init=init,
            final=identity(m),
            exposure=h.hexdigest(),
            elapsed=elapsed,
            original=original,
            stored=check(final, (clean,)),
            retrieval=other,
            audits=audits,
        )
    for key in ("init", "exposure"):
        if results["ordered"][key] != results["permuted"][key]:
            raise ValueError("unpaired")
    z = arrays["ordered_learned"]
    gap = {
        k: interval(z[0] - arrays[k][0]) for k in ("ordered_zero", "permuted_learned")
    }
    read = results["ordered"]
    criterion = dict(
        context=z[0].mean() >= 0.65,
        vs_init=gap["ordered_zero"][0] >= 0.05 and gap["ordered_zero"][1] > 0,
        vs_permutation=gap["permuted_learned"][0] >= 0.05
        and gap["permuted_learned"][1] > 0,
        path=read["stored"]["read_path_mae"] < 0.5 * read["original"]["read_path_mae"],
        retrieval=min(read["retrieval"]["scores"]) >= 0.35,
    )
    criterion = {k: bool(v) for k, v in criterion.items()}
    f = folder / f"seed-{seed}.npz"
    np.savez_compressed(f, **arrays)
    return dict(
        seed=seed,
        results=results,
        fixed=reference,
        context={
            k: v.mean(1).tolist()
            for k, v in arrays.items()
            if k.endswith(("_zero", "_learned"))
        },
        gain=gap,
        criterion=criterion,
        passed=all(criterion.values()),
        raw_sha256=sha(f),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    if not args.run.isalnum():
        raise ValueError("run")
    release = start()
    folder = ROOT / "runs" / args.run
    folder.mkdir(parents=True, exist_ok=False)
    info = large()
    print("Large synthetic update passed", info["parameters"], flush=True)
    answers = []
    for seed in (46, 47):
        result = one(seed, folder)
        answers.append(result)
        print(seed, result["criterion"], flush=True)
    final = dict(
        release=release,
        large=info,
        seeds=answers,
        eligible=all(v["passed"] for v in answers),
        synthetic=True,
    )
    (folder / "results.json").write_text(
        json.dumps(final, indent=2, allow_nan=False) + "\n"
    )
    print("Synthetic screen", final["eligible"], flush=True)


if __name__ == "__main__":
    main()
