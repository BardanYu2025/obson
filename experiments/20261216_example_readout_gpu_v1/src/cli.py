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
from .data import market, panels, raw
from .episodes import schedule
from .metrics import archive, frame, verify_reference, decide
from .encoding import batch, integer, store
from .objective import forward, inspect
from .train import Pair, fit
from .evaluate import swap_panels, evaluate
from .delivery import (
    save_table,
    verify_plan,
    bind,
    restore_core,
    publish,
    export,
    preserve,
    witness,
    stamp,
)

GIB = 2**30
WORKNAME = "babel-example-readout-gpu-v1"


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


def calibrate(device, table, bars, seed):
    pair = Pair(seed, device, 1.0)
    values = []
    for i in range(CFG["calibration_batches"]):
        terms, taps, _ = forward(pair.models[0], batch(bars, table[i], i, device), i)
        *_, log = inspect(pair.models[0], terms, taps)
        values.append([log["base_norm"], log["norms"][-1]])
        del terms, taps
    norms = np.median(values, axis=0)
    if min(norms) <= 1e-10 or not np.isfinite(norms).all():
        raise ArithmeticError("invalid calibration")
    alpha = float(0.5 * norms[0] / norms[1])
    print(
        f"seed {seed} common alpha {alpha:.6g} (training-only gradient norms, no update)",
        flush=True,
    )
    return dict(initial=pair.initial, norms=values, alpha=alpha)


@torch.inference_mode()
def cold_check(pair, q):
    src = integer(q)
    for n in (1, 2, 3, 63, 256, 511, 512):
        x = torch.from_numpy(store(src[:, :n])).to(pair.device)
        for net in pair.models:
            z = net.read(x)[0]
            if z.shape != (len(x), 256) or not torch.isfinite(z).all():
                raise ValueError("prefix")
    changed = src.copy()
    changed[:, 0] += 100
    if not np.array_equal(store(src[:, 1:]), store(changed[:, 1:])):
        raise ValueError("expired row retained")


def disposable(work, device, bars, table, base, seed):
    with tempfile.TemporaryDirectory(dir=work) as name:
        w = Path(name)
        save_table(w, table)
        token = bind(w, {**base, "trial": True})
        save(w / "plan-receipt.json", token)
        pair = Pair(seed, device, base["coefficients"][str(seed)])
        if pair.initial != base["calibration"][str(seed)]["initial"]:
            raise ValueError("calibration initialization mismatch")
        sample = raw(bars, table[0, :4])
        cold_check(pair, sample)
        zero = witness(pair, sample)
        if any(not torch.equal(zero[i], zero[i + 3]) for i in range(3)):
            raise ValueError("initial outputs")
        times = []
        torch.cuda.reset_peak_memory_stats(device)
        for i in range(CFG["preflight_updates"]):
            start = time.monotonic()
            pair.advance(batch(bars, table[i], i, device), audit=i == 0)
            torch.cuda.synchronize(device)
            times.append(time.monotonic() - start)
        folder = w / f"seed-{seed}"
        note = pair.checkpoint(folder, token["sha256"], table)
        if note["final"][0] == note["final"][1]:
            raise ValueError("inactive example objective")
        peek = dict(
            initial=pair.initial,
            gradients=pair.audit,
            first=pair.history[0],
            seconds=float(np.quantile(times[1:], 0.9)),
            peak_bytes=torch.cuda.max_memory_reserved(device),
        )
        idx = table[pair.step]
        publish(w, pair, sample, (raw(bars, idx), bars["m"][idx], bars["m"][idx + 512]))
        print(
            f"Preflight {seed} passed. Paired p90={peek['seconds']:.3f}s, peak reserved={peek['peak_bytes'] / GIB:.2f} GiB",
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
        raise OSError("Need 5 GiB after cache")
    table, exposure = schedule(runs, bars)
    if exposure != read(ROOT / "configs/train-addresses.json"):
        raise ValueError("schedule differs from release")
    seq = panels(runs, bars)
    panel = {(k, p): frame(v, bars, p, k == "calibration") for (k, p), v in seq.items()}
    swaps = swap_panels(runs, bars)
    frames = verify_reference(panel["calibration", 1], panel["development", 1], bars)
    print(
        "Verified 4096 x 96 paired train draws. Fixed AUC up/down",
        frames["1"]["auc"],
        frames["-1"]["auc"],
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
        calibration = {str(n): calibrate(device, table, bars, n) for n in CFG["seeds"]}
        base["calibration"] = calibration
        base["coefficients"] = {k: v["alpha"] for k, v in calibration.items()}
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
    for (split, p), values in panel.items():
        archive(review / f"{split}-{p}.npz", values)
    reports, receipts = {}, {}
    for seed in CFG["seeds"]:
        pair = Pair(seed, device, plan["coefficients"][str(seed)])
        folder = work / f"seed-{seed}"
        folder.mkdir(exist_ok=True)
        start = plan["preflight"][str(seed)]
        if start["initial"] != pair.initial:
            raise ValueError("initial fingerprint")
        fit(pair, bars, table, folder, token, start["initial"], start["first"])
        np.testing.assert_array_equal(pair.history[0], start["first"])
        if release() != src["release"]:
            raise ValueError("source changed")
        # A completed seed is immutable across an interrupted second seed.
        done = folder / "delivered.json"
        if done.is_file():
            old = read(done)
            if old["plan"] != token or old["latest"] != read(folder / "latest.json"):
                raise ValueError("changed delivered run")
            for filename, meta in old["results"].items():
                check(review / filename, meta)
            reports[seed] = read(review / f"score-{seed}.json")
            receipts[seed] = old["receipt"]
            check(work / "download" / receipts[seed]["name"], receipts[seed])
            print("Already delivered and verified seed", seed, flush=True)
            del pair
            continue
        reports[seed] = evaluate(pair, bars, panel, swaps, folder, review)
        receipts[seed] = publish(work, pair, raw(bars, table[0, :4]))
        labels = [f"score-{seed}.json", f"train-{seed}.npz"] + [
            f"{seed}-{k}.npz" for k in [*CFG["arms"], "initial"]
        ]
        save(
            done,
            dict(
                plan=token,
                latest=read(folder / "latest.json"),
                results={k: stamp(review / k) for k in labels},
                receipt=receipts[seed],
            ),
        )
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
