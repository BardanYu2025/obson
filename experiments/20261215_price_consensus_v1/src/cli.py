"""Only an explicit run with a verified plan may perform formal updates."""

import argparse
import fcntl
import gc
import os
import shutil
import signal
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from .identity import ROOT, CFG, SOURCE, sha, read, check, release, revision, save
from .assets import (
    Cache,
    batch,
    schedule,
    import_parent,
    preserve,
    verify_backup,
    replay,
)
from .frozen import load_frozen
from .fit import create, update, checkpoint, restore, witness, evaluate, digest
from .archive import publish, review, write_state, check_restore

GIB = 2**30


def device_setup():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit("Require AutoDL CUDA with BF16")
    if (torch.__version__.split("+")[0], torch.version.cuda, np.__version__) != (
        "2.8.0",
        "12.8",
        "2.3.3",
    ):
        raise SystemExit("Require torch 2.8.0 cu128 and numpy 2.3.3")
    d = torch.device("cuda", torch.cuda.current_device())
    free, total = torch.cuda.mem_get_info(d)
    cap = min(0.88 * total, 84 * GIB)
    torch.cuda.set_per_process_memory_fraction(cap / total, d)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(
        "CUDA",
        torch.cuda.get_device_name(d),
        "free GiB",
        round(free / GIB, 2),
        "cap GiB",
        round(cap / GIB, 2),
        flush=True,
    )
    return d, cap


def load_ck(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def preflight(work, seed, cache, addr, assets, dev, cap, identity):
    torch.cuda.reset_peak_memory_stats(dev)
    frozen = load_frozen(assets, dev)
    initial_hash = [digest(h) for h in frozen]
    error = replay(*frozen, cache, assets, dev)
    print(
        seed,
        "frozen 768-window replay OK, max discrepancy in log bp",
        error,
        flush=True,
    )
    heads, opts = create(seed, dev)
    start = digest(heads["free"])
    hist = []
    timing = []
    for i in range(6):
        torch.cuda.synchronize(dev)
        t = time.monotonic()
        x = batch(cache, addr[i], dev)
        hist.append(update(frozen, heads, opts, x, i + 1, inspect=(i == 1)))
        torch.cuda.synchronize(dev)
        timing.append(time.monotonic() - t)
    if [digest(h) for h in frozen] != initial_hash:
        raise ValueError("Updated parent")
    with tempfile.TemporaryDirectory(dir=work) as output:
        path = Path(output) / "trial.pt"
        write_state(path, checkpoint(heads, opts, seed, identity, 6, hist))
        expected = witness(frozen, heads, x[:2])
        test, _ = restore(load_ck(path), identity, dev, seed)
        for u, v in zip(witness(frozen, test, x[:2]), expected, strict=True):
            torch.testing.assert_close(u, v, rtol=2e-5, atol=2e-5)
    peak = torch.cuda.max_memory_reserved(dev)
    if peak > cap * 0.94:
        raise RuntimeError("Insufficient VRAM margin")
    speed = float(np.median(timing[2:]))
    print(
        seed,
        "seconds per three-head step",
        round(speed, 4),
        "peak GiB",
        round(peak / GIB, 2),
        flush=True,
    )
    return dict(
        parent=initial_hash,
        initial=start,
        price_replay_max=error,
        seconds=speed,
        peak_bytes=peak,
        steps=hist,
        temporary_updates_only=True,
    )


def checked_plan(work, identity):
    plan = read(work / "plan.json")
    if (
        read(work / "plan-receipt.json")["sha256"] != sha(work / "plan.json")
        or plan["identity"] != identity
        or plan["protocol"] != CFG
    ):
        raise ValueError("Plan mismatch")
    return plan


def keep(folder, models, opts, seed, ident, t, hist):
    if shutil.disk_usage(folder).free < CFG["checkpoint_disk_gib"] * GIB:
        raise OSError("Low free disk")
    out = folder / f"step-{t}.pt"
    write_state(out, checkpoint(models, opts, seed, ident, t, hist))
    save(
        folder / "latest.json",
        dict(step=t, file=out.name, bytes=out.stat().st_size, sha256=sha(out)),
    )
    for f in folder.glob("step-*.pt"):
        if f.stem[5:].isdigit() and int(f.stem[5:]) < t:
            f.unlink()
    return out


def verify_done(work, seed, identity):
    folder = work / f"seed-{seed}"
    done = read(folder / "complete.json")
    path = work / "download" / f"consensus-{seed}.tar.gz"
    side = Path(str(path) + ".json")
    if done["identity"] != identity or done["receipt"] != sha(side):
        raise ValueError("Invalid completion record")
    receipt = read(side)
    check(path, receipt)
    rec = read(folder / "latest.json")
    if (
        rec["step"] != CFG["steps"]
        or rec["sha256"] != receipt["checkpoint"]
        or not receipt["clean_restore"]
    ):
        raise ValueError("Missing final checkpoint")
    check(folder / f"step-{CFG['steps']}.pt", rec)
    for k, v in receipt["members"].items():
        if k.startswith("reports/"):
            check(folder / k, v)
    return read(folder / "reports/metrics.json")


def run(work, seed, plan, cache, addr, assets, device):
    folder = work / f"seed-{seed}"
    reports = folder / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    identity = dict(
        plan=sha(work / "plan.json"),
        release=release(),
        parent=SOURCE["parents"][f"event-{seed}"]["sha256"],
        seed=seed,
    )
    if (folder / "complete.json").exists():
        return verify_done(work, seed, identity)
    frozen = load_frozen(assets, device)
    profile = plan["profiles"][str(seed)]
    if [digest(m) for m in frozen] != profile["parent"]:
        raise ValueError("Frozen parent changed")
    hist = []
    if (folder / "latest.json").exists():
        rec = read(folder / "latest.json")
        path = folder / f"step-{int(rec['step'])}.pt"
        check(path, rec)
        state = load_ck(path)
        if state["step"] != rec["step"]:
            raise ValueError("Wrong step")
        heads, opts = restore(state, identity, device, seed)
        hist = state["history"]
        del state
    else:
        heads, opts = create(seed, device)
        if digest(heads["free"]) != profile["initial"]:
            raise ValueError("Fresh start mismatch")
    print("Seed", seed, "resume", len(hist), "target", CFG["steps"], flush=True)
    for t in range(len(hist) + 1, CFG["steps"] + 1):
        x = batch(cache, addr[t - 1], device)
        row = update(
            frozen, heads, opts, x, t, inspect=(t == 1 or t % CFG["checkpoint"] == 0)
        )
        hist.append(row)
        if t == 1 or t % 64 == 0:
            values = {k: round(v["loss"], 4) for k, v in row["arms"].items()}
            print(f"seed={seed} step={t}/{CFG['steps']} losses={values}", flush=True)
        if t % CFG["checkpoint"] == 0 or t == CFG["steps"]:
            path = keep(folder, heads, opts, seed, identity, t, hist)
    if [digest(m) for m in frozen] != profile["parent"]:
        raise ValueError("Frozen parameter changed")
    save(reports / "history.json", hist)
    print("Scoring fixed development windows", seed, flush=True)
    scores = evaluate(cache, assets, heads, frozen[1], device, reports)
    save(reports / "metrics.json", scores)
    sample = batch(cache, addr[0][:2], device)
    example = dict(x=sample.cpu(), outputs=witness(frozen, heads, sample))
    gc.collect()
    torch.cuda.empty_cache()
    publish(work, seed, folder, assets, path, identity, example)
    side = work / "download" / f"consensus-{seed}.tar.gz.json"
    save(folder / "complete.json", dict(identity=identity, receipt=sha(side)))
    return verify_done(work, seed, identity)


def operate(action, work, parent):
    release_id = release()
    if action == "archive":
        return preserve(
            parent / "download", work / "download" / "event-memory-0fe1ea31-backup.tar"
        )
    revision_id = revision()
    if action == "run" and not (work / "plan-receipt.json").is_file():
        raise SystemExit("First run preflight, then run explicitly.")
    print("Release", release_id, revision_id, "output", work, flush=True)
    print(
        "Checking immutable market cache, parent exports and sample order", flush=True
    )
    cache = Cache(parent / "cache")
    addr = schedule(cache)
    locations = {
        s: import_parent(parent / "download", s, work / f"source-{s}")
        for s in CFG["seeds"]
    }
    if action == "check":
        print("Inputs verified. No GPU work.", flush=True)
        return
    dev, cap = device_setup()
    identity = dict(
        release=release_id,
        commit=revision_id,
        torch=str(torch.__version__),
        numpy=np.__version__,
        cuda=torch.version.cuda,
        capability=list(torch.cuda.get_device_capability(dev)),
        exposure=CFG["exposure"],
    )
    if action == "preflight":
        if (work / "plan-receipt.json").exists():
            plan = checked_plan(work, identity)
            print(
                "Using locked plan; estimated update hours", plan["hours"], flush=True
            )
            return
        if any((work / f"seed-{s}").exists() for s in CFG["seeds"]):
            raise RuntimeError("Cannot replace plan of existing run")
        if shutil.disk_usage(work).free < CFG["start_disk_gib"] * GIB:
            raise OSError("Need 6 GiB after importing parents")
        profiles = {}
        for seed in CFG["seeds"]:
            gc.collect()
            torch.cuda.empty_cache()
            profiles[str(seed)] = preflight(
                work, seed, cache, addr, locations[seed], dev, cap, identity
            )
        hours = CFG["steps"] * sum(v["seconds"] for v in profiles.values()) / 3600
        save(
            work / "plan.json",
            dict(identity=identity, protocol=CFG, profiles=profiles, hours=hours),
        )
        save(work / "plan-receipt.json", dict(sha256=sha(work / "plan.json")))
        print(
            f"Preflight passed. Two frozen seeds, three matched readouts each. Estimated updates {hours:.2f} h excluding save, scoring and export.",
            flush=True,
        )
        return
    plan = checked_plan(work, identity)
    results = {}
    for s in CFG["seeds"]:
        results[str(s)] = run(work, s, plan, cache, addr, locations[s], dev)
    review(work, results)


def interrupt(*_):
    raise KeyboardInterrupt("Stopping at last complete checkpoint")


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "action",
        choices=["check", "archive", "verify-backup", "preflight", "run", "restore"],
    )
    p.add_argument("path", nargs="?", type=Path)
    args = p.parse_args()
    torch.set_num_threads(4)
    if args.action == "verify-backup":
        return verify_backup(args.path)
    if args.action == "restore":
        return check_restore(args.path, device_setup()[0])
    parent = Path(
        os.getenv("CONSENSUS_PARENT", "/root/autodl-tmp/babel-event-memory-v3")
    ).resolve()
    work = Path(
        os.getenv("CONSENSUS_WORK", "/root/autodl-tmp/babel-price-consensus-v1")
    ).resolve()
    if (
        parent == work
        or parent in work.parents
        or work in parent.parents
        or ROOT == work
        or ROOT in work.parents
    ):
        raise ValueError("Separate output required")
    (work / "download").mkdir(parents=True, exist_ok=True)
    with (work / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Already running. No additional worker.")
        signal.signal(signal.SIGTERM, interrupt)
        try:
            operate(args.action, work, parent)
        except (Exception, KeyboardInterrupt) as err:
            folder = work / "download" / f"interrupted-{time.time_ns()}"
            folder.mkdir()
            saved = []
            for seed in CFG["seeds"]:
                d = work / f"seed-{seed}"
                if not (d / "latest.json").is_file() or (d / "complete.json").exists():
                    continue
                rec = read(d / "latest.json")
                path = d / f"step-{int(rec['step'])}.pt"
                if (
                    not path.is_symlink()
                    and path.is_file()
                    and sha(path) == rec["sha256"]
                ):
                    os.link(path, folder / f"{seed}-{path.name}")
                    saved.append([seed, rec])
            save(
                folder / "reason.json",
                dict(error=str(err), action=args.action, saved=saved),
            )
            raise


if __name__ == "__main__":
    main()
