"""CUDA only. Validate the sealed plan before allocating any formal optimizers."""

import fcntl
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import numpy as np
import torch
from .data import market, schedule, windows
from .evaluate import evaluate, predict
from .identity import CFG, ROOT, atomic, read, save, sha, check, release, revision
from .pack import publish, export_review, verify_restore
from .panel import panel
from .train import Pair, ARMS, digest

GIB = 2**30


def device_setup():
    if not torch.cuda.is_available() or (
        torch.__version__.split("+")[0],
        torch.version.cuda,
        np.__version__,
    ) != ("2.8.0", "12.8", "2.3.3"):
        raise SystemExit("Require CUDA, torch 2.8.0 cu128 and numpy 2.3.3")
    dev = torch.device("cuda", torch.cuda.current_device())
    free, total = torch.cuda.mem_get_info(dev)
    cap = min(0.88 * total, CFG["allocation_gib"] * GIB)
    torch.cuda.set_per_process_memory_fraction(cap / total, dev)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    print(
        "CUDA", torch.cuda.get_device_name(dev), f"free {free / GIB:.1f} GiB, cap {cap / GIB:.1f} GiB"
    )
    return dev


def plan_at(work, source):
    path = work / "plan.json"
    check(path, read(work / "plan-receipt.json"))
    v = read(path)
    if v["source"] != source or v["protocol"] != CFG:
        raise ValueError("Different environment or experiment")
    return v, sha(path)


def write_plan(work, body):
    path = work / "plan.json"
    save(path, body)
    save(work / "plan-receipt.json", dict(sha256=sha(path), bytes=path.stat().st_size))
    return sha(path)


def test_updates(work, seed, device, bars, items, prefix, source):
    torch.cuda.reset_peak_memory_stats(device)
    pair = Pair(seed, device)
    folder = work / f"seed-{seed}"
    plan = write_plan(work, dict(source=source, disposable=True))
    times = []
    audit = []
    for idx, q in enumerate(items[:34]):
        start = time.monotonic()
        row = pair.update(bars, q, idx < 2)
        torch.cuda.synchronize(device)
        if idx >= 2:
            times.append(time.monotonic() - start)
        else:
            audit.append(row)
    grads = np.asarray(audit[0]["task_by_branch"])
    if not (
        (grads[:, 0, 0] > 0).all()
        and (grads[:, 1, 1] > 0).all()
        and (grads[:, 2, 0] > 0).all()
        and audit[1]["child_grad"][1] > 0
    ):
        raise ValueError("Inactive objective or position inputs")
    start = time.monotonic()
    pair.checkpoint(folder, plan, items, prefix)
    ck = time.monotonic() - start
    x = torch.tensor(windows(bars, items[0].rows[:4, 3]), dtype=torch.float32)
    start = time.monotonic()
    publish(work, pair, x)
    export = time.monotonic() - start
    row = pair.update(bars, items[34], True)
    again = Pair(seed, device)
    again.restore(folder, plan, items, prefix)
    if again.update(bars, items[34], True) != row or any(
        digest(a.state_dict()) != digest(b.state_dict())
        for a, b in zip(pair.models, again.models, strict=True)
    ):
        raise ValueError("Resume not exact")
    peak = torch.cuda.max_memory_reserved(device) / GIB
    p90 = float(np.quantile(times, 0.90))
    print(
        f"Seed {seed}, identical start {pair.initial}, replay OK, paired p90 {p90:.4f}s, peak {peak:.2f} GiB"
    )
    return dict(
        initial=pair.initial, peak_gib=peak, paired_p90=p90, audit=audit, checkpoint=ck, export=export
    )


def preflight(work, source, device, bars, items, prefix, panels, setup, deadline):
    if (work / "plan-receipt.json").exists():
        plan_at(work, source)
        print("Existing preflight verified")
        return
    checks = {}
    for seed in CFG["seeds"]:
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            checks[str(seed)] = test_updates(Path(tmp), seed, device, bars, items, prefix, source)
    if len({v["initial"] for v in checks.values()}) != len(CFG["seeds"]):
        raise ValueError("Identical seeds")
    # Time all query paths on training data. No learned model scores development here.
    group = model_grid([Pair(s, device) for s in CFG["seeds"]], device)
    size = CFG["eval_batch"]
    ids = np.concatenate([q.rows[:, 3] for q in items[:16]])
    start = time.monotonic()
    for i in range(0, len(ids), size):
        predict(bars, ids[i : i + size], group, device)
    torch.cuda.synchronize(device)
    scoring = (
        (time.monotonic() - start)
        / len(ids)
        * sum(len(bank) + len(q) for bank, q, _ in panels.values())
    )
    updates = sum(
        v["paired_p90"] * CFG["steps"]
        + v["checkpoint"] * CFG["steps"] / CFG["checkpoint"]
        + v["export"]
        for v in checks.values()
    )
    estimate = 1.5 * (setup + scoring + updates) + 180
    print(
        f"Estimated guarded formal seconds {estimate:.0f}, available {deadline - time.monotonic():.0f}"
    )
    if time.monotonic() + estimate > deadline:
        raise TimeoutError("Cannot fit the full comparison")
    stamp = write_plan(work, dict(source=source, protocol=CFG, checks=checks, guarded_seconds=estimate))
    print(f"Preflight passed. Two pairs, {CFG['steps']} updates each. Plan", stamp)


def model_grid(pairs, device):
    models = {"zero": (Pair(CFG["seeds"][0], device).models[0], False)}
    for pair in pairs:
        for i, key in enumerate(ARMS):
            models[f"{key}-{pair.seed}"] = (pair.models[i], bool(i))
        models[f"position-{pair.seed}_no_child"] = (pair.models[1], False)
    return models


def train(work, source, device, bars, items, prefix, panels, deadline):
    plan, stamp = plan_at(work, source)
    pairs = []
    review = work / "review"
    with atomic(review / "training.npz") as tmp, tmp.open("wb") as f:
        np.savez_compressed(
            f,
            questions=np.array([[q.start, q.end, q.lag] for q in items], dtype="<i8"),
            rows=np.stack([q.rows for q in items]),
            signs=np.stack([q.signs for q in items]),
            sizes=np.stack([q.sizes for q in items]),
            pairs=np.concatenate([q.pairs for q in items]),
            offsets=np.cumsum([0] + [len(q.pairs) for q in items]),
        )
    receipts = []
    for seed in CFG["seeds"]:
        pair = Pair(seed, device)
        folder = work / f"seed-{seed}"
        if pair.initial != plan["checks"][str(seed)]["initial"]:
            raise ValueError("Different starting weights")
        if (folder / "latest.json").exists():
            pair.restore(folder, stamp, items, prefix)
            if pair.history[:2] != plan["checks"][str(seed)]["audit"]:
                raise ValueError("Unverified start")
        print(f"Seed {seed} both arms from {pair.step} to {CFG['steps']}, start {pair.initial}")
        start = time.monotonic()
        for j in range(pair.step, CFG["steps"]):
            if time.monotonic() >= deadline:
                raise TimeoutError("Budget. Retain the last paired checkpoint")
            log = (j + 1) % CFG["checkpoint"] == 0 or j + 1 == CFG["steps"]
            rec = pair.update(bars, items[j], log or j < 2)
            if j < 2 and rec != plan["checks"][str(seed)]["audit"][j]:
                raise ValueError("Formal start differs from preflight")
            if log:
                pair.checkpoint(folder, stamp, items, prefix)
                print(
                    seed,
                    pair.step,
                    "direction/size/ranking",
                    np.round(
                        np.mean([v["terms"] for v in pair.history[-CFG["checkpoint"] :]], 0), 5
                    ).tolist(),
                    "exposure",
                    pair.chain[:12],
                    "active seconds this invocation",
                    round(time.monotonic() - start, 2),
                )
        if pair.step != CFG["steps"] or pair.chain != source["exposure"]["digest"]:
            raise ValueError("Different budget")
        save(
            review / f"history-{seed}.json",
            dict(initial=pair.initial, exposure=pair.chain, updates=pair.history),
        )
        dst = work / "download" / f"position-pair-{seed}.tar.gz"
        if dst.with_suffix(".gz.json").exists():
            receipt = read(dst.with_suffix(".gz.json"))
            check(dst, receipt)
            check(folder / f"step-{pair.step}.pt", receipt["members"][f"step-{pair.step}.pt"])
        else:
            x = torch.tensor(windows(bars, items[0].rows[:4, 3]), dtype=torch.float32)
            receipt = publish(work, pair, x)
        receipts.append(receipt)
        pairs.append(pair)
    if release() != source["release"]:
        raise ValueError("Source changed while running")
    print("Scoring both seeds, fixed projection, trained boundary and zero updates")
    outcome = evaluate(panels, bars, model_grid(pairs, device), device, review)
    export_review(work, receipts)
    print("Development complete", outcome["decision"])


def execute(mode, work, deadline):
    t = time.monotonic()
    source = dict(release=release(), revision=revision())
    device = device_setup()
    source.update(
        gpu=torch.cuda.get_device_name(device), torch=str(torch.__version__), numpy=np.__version__
    )
    if (work / "complete.json").exists():
        note = read(work / "complete.json")
        plan = read(work / "plan.json")
        if (
            source != {k: plan["source"][k] for k in source}
            or plan_at(work, plan["source"])[1] != note["plan"]
        ):
            raise ValueError("Invalid completed run")
        for r in [note["review"], *note["archives"]]:
            check(work / "download" / r["name"], r)
        print("Already complete. Packages verified", work / "download")
        return
    runs, bars = market(work)
    if shutil.disk_usage(work).free < CFG["free_disk_gib"] * GIB:
        raise OSError("Need 3 GiB free after cache")
    print("Verifying the full fixed schedule")
    items, prefix, stats = schedule(runs, bars)
    source["exposure"] = stats
    print(stats)
    panels = {k: panel(runs, bars, k) for k in CFG["periods"]}
    if mode == "preflight":
        preflight(work, source, device, bars, items, prefix, panels, time.monotonic() - t, deadline)
    else:
        train(work, source, device, bars, items, prefix, panels, deadline)


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "restore":
        base = Path(sys.argv[2]).resolve()
        if base / "experiment" != ROOT:
            raise ValueError("Run from isolated archive")
        return verify_restore(base, device_setup())
    mode, folder, stop, fd = sys.argv[1:]
    work = Path(folder)
    if mode not in ("preflight", "run") or not os.path.samestat(
        os.fstat(int(fd)), (work / ".lock").stat()
    ):
        raise ValueError("Use scripts/autodl.sh")
    fcntl.flock(int(fd), fcntl.LOCK_EX | fcntl.LOCK_NB)
    import signal

    def terminate(*_):
        raise KeyboardInterrupt("SIGTERM")

    signal.signal(signal.SIGTERM, terminate)
    try:
        execute(mode, work, float(stop))
    except BaseException as exc:
        from .pack import preserve

        try:
            preserve(work, mode, exc)
        except Exception as e:
            print("Could not copy interruption evidence. Check local latest.json", e)
        raise


if __name__ == "__main__":
    main()
