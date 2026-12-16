"""Single CUDA device, one writer lock, explicit preflight and explicit launch."""

import fcntl
import os
import platform
import signal
import shutil
import sys
import tempfile
import time
from pathlib import Path
import numpy as np
import torch
from .identity import CFG, ROOT, SOURCE, release, revision, read, save, sha, check
from .data import market, exposures, raw, as_inputs
from .train import Pair, fit, tensors
from .evaluate import certify, evaluate, decide
from .delivery import (
    save_table,
    verify_plan,
    bind,
    restore_core,
    publish,
    export,
    preserve,
    witness,
)

GIB = 2**30
WORKNAME = "babel-reference-gpu-v1"


def device_setup():
    if (np.__version__, torch.__version__.split("+")[0], torch.version.cuda) != (
        "2.3.3",
        "2.8.0",
        "12.8",
    ):
        raise RuntimeError("Use numpy 2.3.3 and torch 2.8.0+cu128")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise RuntimeError("Use scripts/autodl.sh")
    device = torch.device("cuda", torch.cuda.current_device())
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    free, total = torch.cuda.mem_get_info(device)
    cap = min(CFG["max_gpu_fraction"] * total, CFG["cap_gib"] * GIB)
    torch.cuda.set_per_process_memory_fraction(float(cap / total), device)
    print(
        f"CUDA {torch.cuda.get_device_name(device)} free={free / GIB:.2f} GiB, allocator cap={cap / GIB:.2f} GiB",
        flush=True,
    )
    return device


def source(device):
    return dict(
        release=release(),
        commit=revision(),
        python=platform.python_version(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        numpy=np.__version__,
        gpu=torch.cuda.get_device_name(device),
        capability=list(torch.cuda.get_device_capability(device)),
    )


def disposable(work, device, bars, table, base, seed):
    # A complete isolated pack verifies the next step in a clean process.
    with tempfile.TemporaryDirectory(dir=work) as name:
        w = Path(name)
        save_table(w, table)
        token = bind(w, {**base, "trial": True})
        save(w / "plan-receipt.json", token)
        pair = Pair(seed, device)
        sample = raw(bars, table[0, :4])
        zero = witness(pair, sample)
        for i in (0, 2):
            if not torch.equal(zero[i], zero[i + 3]):
                raise ValueError("different initial record")
        if torch.equal(zero[1], zero[4]):
            raise ValueError("inactive origin switch")
        flat = witness(pair, np.full_like(sample, 100.0))
        if any(torch.count_nonzero(flat[i]).item() for i in [0, 2, 3, 5]):
            raise ValueError("false change on a flat window")
        times = []
        torch.cuda.reset_peak_memory_stats(device)
        for i in range(CFG["preflight_updates"]):
            start = time.monotonic()
            inputs = tensors(as_inputs(raw(bars, table[i])), device)
            pair.advance(inputs, audit=i == 0)
            torch.cuda.synchronize(device)
            times.append(time.monotonic() - start)
        folder = w / f"seed-{seed}"
        pair.checkpoint(folder, token["sha256"], table)
        peek = dict(
            initial=pair.initial,
            gradients=pair.audit,
            first=pair.history[0],
            seconds=float(np.quantile(times[1:], 0.9)),
            peak_bytes=torch.cuda.max_memory_reserved(device),
        )
        publish(w, pair, sample, raw(bars, table[pair.step]))
        print(
            f"Preflight {seed} passed, paired step p90={peek['seconds']:.3f}s, peak reserved={peek['peak_bytes'] / GIB:.2f} GiB",
            flush=True,
        )
        return peek


def execute(work, cmd):
    device = device_setup()
    src = source(device)
    if (work / "complete.json").is_file():
        complete = read(work / "complete.json")
        if complete["plan"] != sha(work / "plan.json"):
            raise ValueError("unexpected completed plan")
        for spec in [complete["review"], *complete["archives"].values()]:
            check(work / "download" / spec["name"], spec)
        print("Already complete. Packages verified.", work / "download", flush=True)
        return
    if cmd == "run" and not (work / "plan-receipt.json").is_file():
        raise ValueError("Run preflight first")
    print("Verifying data and exact paired addresses", flush=True)
    runs, bars = market(work)
    if shutil.disk_usage(work).free < CFG["free_disk_gib"] * GIB:
        raise OSError("Need 3 GiB after cache")
    table, panel, exposure = exposures(runs, bars)
    if exposure != SOURCE["exposure"]:
        raise ValueError("schedule differs from release")
    frames = certify(panel, bars)
    print(
        "Verified 4096 x 96 shared parents, calibration 1373, development 11214, hard pairs 228",
        flush=True,
    )
    base = dict(
        source=src,
        protocol=CFG,
        exposure=exposure,
        frames=frames,
        cache=SOURCE["cache"],
    )
    if (work / "plan-receipt.json").exists():
        plan, token, loaded = verify_plan(work)
        if (
            plan.get("trial")
            or any(plan.get(k) != v for k, v in base.items())
            or not np.array_equal(table, loaded)
        ):
            raise ValueError("Source, GPU environment or data differ from preflight")
        if cmd == "preflight":
            print("Existing preflight verified. Run is a separate command.", flush=True)
            return
    elif cmd == "preflight":
        if any(work.glob("seed-*")):
            raise ValueError("Missing receipt for an existing run")
        pilots = {
            str(n): disposable(work, device, bars, table, base, n) for n in CFG["seeds"]
        }
        hours = sum(r["seconds"] for r in pilots.values()) * CFG["updates"] / 3600
        if source(device) != src:
            raise ValueError("release changed during preflight")
        save_table(work, table)
        plan = {**base, "preflight": pilots, "estimated_update_hours": hours}
        token = bind(work, plan)
        save(work / "plan-receipt.json", token)
        print(
            f"Preflight passed. Four runs at 4096 updates each, ~{hours:.2f} h for updates only, plus scoring and exports. No formal training started.",
            flush=True,
        )
        return
    else:
        raise RuntimeError("missing receipt")
    review = work / "review"
    review.mkdir(exist_ok=True)
    reports, receipts = {}, {}
    for seed in CFG["seeds"]:
        pair = Pair(seed, device)
        folder = work / f"seed-{seed}"
        folder.mkdir(exist_ok=True)
        start = plan["preflight"][str(seed)]
        if start["initial"] != pair.initial:
            raise ValueError("initial fingerprint")
        fit(pair, bars, table, folder, token, start["initial"], start["first"])
        np.testing.assert_array_equal(pair.history[0], start["first"])
        if release() != src["release"]:
            raise ValueError("source changed")
        reports[seed] = evaluate(pair, bars, panel, plan, folder, review)
        receipts[seed] = publish(work, pair, raw(bars, table[0, :4]))
        print("Verified archive", receipts[seed]["name"], flush=True)
        del pair
    if source(device) != src:
        raise ValueError("source changed during scoring")
    export(work, receipts, decide(reports))


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "restore":
        root = Path(sys.argv[2]).resolve()
        if ROOT != root / "experiment":
            raise ValueError("Restore from freshly extracted package only")
        restore_core(root, device_setup())
        return
    if sys.argv[1:] not in (["preflight"], ["run"]):
        raise SystemExit("Use preflight or run")
    work = Path(os.getenv("BABEL_WORK", "/root/autodl-tmp/" + WORKNAME)).resolve()
    if work.name != WORKNAME:
        raise ValueError("Use dedicated output folder " + WORKNAME)
    work.mkdir(parents=True, exist_ok=True)
    with (work / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(
                "An existing preflight or training process owns this folder."
            )
        h = release()
        revision()
        identity = work / "owner.json"
        if identity.exists():
            if read(identity) != dict(release=h):
                raise ValueError("Different experiment")
        else:
            if any(f.name != ".lock" for f in work.iterdir()):
                raise ValueError("Unknown existing output")
            save(identity, dict(release=h))
        download = work / "download"
        download.mkdir(exist_ok=True)
        if work.parent == Path("/root/autodl-tmp"):
            alias = work.parent / "download" / WORKNAME
            alias.parent.mkdir(exist_ok=True)
            if not alias.is_symlink() and not alias.exists():
                alias.symlink_to(download, target_is_directory=True)

        def stop(*_):
            raise KeyboardInterrupt("SIGTERM")

        signal.signal(signal.SIGTERM, stop)
        print("Output", work, flush=True)
        try:
            execute(work, sys.argv[1])
        except BaseException as exc:
            try:
                preserve(work, sys.argv[1], exc)
            except Exception as issue:
                print(
                    "Failed to export diagnostics. Keep work folder.",
                    repr(issue),
                    flush=True,
                )
            raise


if __name__ == "__main__":
    main()
