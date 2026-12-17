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
from .identity import CFG, ROOT, SOURCE, release, revision, read, save, check
from .data import market
from .panel import build
from .train import Trial, ARMS, quotes, payload, checkpoint, fit, resume
from .evaluate import evaluate, decide, fixed_scores, roundtrip
from .delivery import (
    bind,
    verify,
    publish,
    export,
    preserve,
    seed_files,
    restore_core,
    stamp,
    check_receipt,
)

GIB = 2**30
WORKNAME = "babel-path-supervision-gpu-v1"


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


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def disposable(work, device, bars, panels, base, seed):
    # The pilot uses train-only windows. Never score development during preflight.
    table = panels["schedule"]
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        out = Path(tmp)
        folder = out / f"seed-{seed}"
        folder.mkdir()
        t = Trial(seed, device, CFG["preflight_base"], CFG["preflight_steps"])
        token = bind(out, {**base, "trial": True}, panels)
        timing = [[], []]
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        for i in range(t.total - 1):
            phase = int(i >= t.limits[0])
            j = i if not phase else CFG["base_steps"] + i - t.limits[0]
            sync(device)
            start = time.monotonic()
            t.advance(quotes(bars, table[j]))
            sync(device)
            timing[phase].append(time.monotonic() - start)
            if t.step == t.limits[0]:
                t.calibrate(
                    payload(quotes(bars, table[k]), k, device)[0]
                    for k in range(
                        CFG["base_steps"],
                        CFG["base_steps"] + CFG["calibration_batches"],
                    )
                )
        checkpoint(t, folder, token)
        # Time an actual full branch including the byte round trip.
        q = quotes(bars, np.resize(table[0], CFG["eval_batch"]))[:, 1:]
        sync(device)
        start = time.monotonic()
        roundtrip(t.models["C"].memory, q)
        sync(device)
        replay = time.monotonic() - start
        peak = (
            torch.cuda.max_memory_reserved(device) / GIB
            if device.type == "cuda"
            else 0.0
        )
        publish(
            out,
            t,
            q[:4],
            quotes(bars, table[CFG["base_steps"] + t.limits[1] - 1]),
        )
        speed = [float(np.median(v[1:])) for v in timing]
        print(
            f"Preflight seed {seed} passed. Base {speed[0]:.3f}s, matched trio {speed[1]:.3f}s, reserved {peak:.2f} GiB",
            flush=True,
        )
        return dict(
            initial=t.base_init,
            first=t.logs["base"][0],
            calibration=t.calibration,
            scale=t.scale,
            seconds=speed,
            peak=peak,
            measurement=timing,
            eval_seconds=replay,
            shared=t.shared,
            audits=t.audits,
        )


def run_all(work, device, bars, panels, plan, token):
    review = work / "review"
    review.mkdir(exist_ok=True)
    reports, receipts = {}, {}
    for seed in CFG["seeds"]:
        key = str(seed)
        folder = work / f"seed-{seed}"
        folder.mkdir(exist_ok=True)
        delivered = folder / "delivered.json"
        start = plan["pilots"][key]
        t = Trial(seed, device, CFG["base_steps"], CFG["branch_steps"])
        if start["initial"] != t.base_init:
            raise ValueError("initialization differs")
        if delivered.is_file():
            note = read(delivered)
            if note["plan"] != token or note["latest"] != read(folder / "latest.json"):
                raise ValueError("delivered seed identity")
            resume(t, folder, token)
            if t.step != t.total:
                raise ValueError("not terminal")
            for f in seed_files(work, seed):
                check(f, note["results"][f.name])
            receipts[key] = note["archive"]
            check_receipt(work, receipts[key])
            reports[key] = {}
            for name in ("zero", "parent", "initial", *ARMS):
                with np.load(review / f"{seed}-{name}.npz", allow_pickle=False) as data:
                    reports[key][name] = {
                        k: data[k] for k in data.files if k != "local_projection"
                    }
            print("Verified completed seed", seed, flush=True)
        else:
            fit(t, folder, token, panels["schedule"], bars, start["first"])
            if release() != plan["source"]["release"]:
                raise ValueError("code changed")
            save(
                review / f"training-{seed}.json",
                dict(
                    initial=t.base_init,
                    shared=t.shared,
                    scale=t.scale,
                    calibration=t.calibration,
                    stream=t.stream,
                    logs=t.logs,
                    audits=t.audits,
                ),
            )
            reports[key] = evaluate(t, bars, panels, review)
            receipts[key] = publish(
                work,
                t,
                quotes(bars, panels["schedule"][0, :4])[:, 1:],
            )
            save(
                delivered,
                dict(
                    plan=token,
                    latest=read(folder / "latest.json"),
                    archive=receipts[key],
                    results={f.name: stamp(f) for f in seed_files(work, seed)},
                ),
            )
        del t
    if (
        read(review / "training-42.json")["stream"]
        != read(review / "training-43.json")["stream"]
    ):
        raise ValueError("seed exposure mismatch")
    fixed = fixed_scores(panels, bars, review)
    if verify(work, False)[1] != token:
        raise ValueError("plan changed")
    export(work, receipts, decide(reports, fixed, panels))


def execute(work, cmd):
    device = device_setup()
    src = source(device)
    if (work / "complete.json").exists():
        done = read(work / "complete.json")
        if verify(work, False)[1] != done["plan"]:
            raise ValueError("completion plan")
        for note in [done["review"], *done["archives"].values()]:
            check_receipt(work, note)
        print("Already complete. Packages verified.", flush=True)
        return
    receipt = work / "plan-receipt.json"
    if cmd == "run" and not receipt.exists():
        raise ValueError("Run preflight first")
    runs, bars = market(work)
    if shutil.disk_usage(work).free < CFG["free_disk_gib"] * GIB:
        raise OSError("Need 5 GiB after cache")
    panels, exposure = build(runs, bars)
    if exposure != read(ROOT / "configs/panel.json"):
        raise ValueError("training or evaluation addresses changed")
    print(
        "Verified paired batches, 2682 questions x 16 phases, 27 time blocks.",
        flush=True,
    )
    base = dict(source=src, protocol=CFG, cache=SOURCE["cache"], exposure=exposure)
    if receipt.exists():
        plan, token = verify(work, False)
        if any(plan.get(k) != v for k, v in base.items()):
            raise ValueError("Preflight environment or data changed")
        if cmd == "preflight":
            print("Existing preflight verified. Use run separately.", flush=True)
            return
        run_all(work, device, bars, panels, plan, token)
    else:
        if cmd != "preflight" or any(work.glob("seed-*")):
            raise ValueError("Cannot create new plan over existing work")
        pilots = {
            str(seed): disposable(work, device, bars, panels, base, seed)
            for seed in CFG["seeds"]
        }
        if src != source(device):
            raise ValueError("source changed")
        updates = (
            sum(
                a["seconds"][0] * CFG["base_steps"]
                + a["seconds"][1] * CFG["branch_steps"]
                for a in pilots.values()
            )
            / 3600
        )
        n = (
            48 * len(panels["order"])
            + len(panels["cal_start"])
            + len(panels["dev_start"])
        )
        scoring = (
            sum(a["eval_seconds"] * 6 * n / CFG["eval_batch"] for a in pilots.values())
            / 3600
        )
        bind(
            work,
            dict(
                **base,
                trial=False,
                pilots=pilots,
                update_hours=updates,
                approx_replay_hours=scoring,
            ),
            panels,
        )
        verify(work, False)
        print(
            f"Preflight passed. Each seed: 4096 common + 3 x 2048 paired updates. Rough training {updates:.2f} h + replay {scoring:.2f} h excluding other scoring, save and export. No formal training started.",
            flush=True,
        )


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
