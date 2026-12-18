"""AutoDL only. Separate disposable preflight and explicitly invoked training."""

import fcntl
import os
import platform
import shutil
import signal
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from .address import prepare_market
from .challenge import support, validate_challenge
from .curves import measure, training_point, verify_points
from .data import digest, market
from .delivery import (
    bind,
    check_receipt,
    checkpoint,
    export,
    preserve,
    publish,
    restore_core,
    resume,
    seed_files,
    stamp,
    verify,
)
from .evaluate import checks, evaluate, fixed_scores, watch
from .identity import CFG, ROOT, check, read, release, revision, save
from .panel import raw_batch, singles
from .readout import encode, learned, read_events, turn_values
from .scope import validate_completed
from .scoring import decide
from .train import ARMS, Trial, fingerprint, log_step, planned_stream
from .trajectory import deliver_curves

GIB = 2**30
WORKNAME = "babel-disjoint-clock-gpu-v3"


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


def pilot(work, bars, p, base, seed, device, timing_rows):
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        root = Path(tmp)
        token = bind(root, dict(**base, pilot=True), p)
        t = Trial(seed, device)
        sample = raw_batch(bars, p, seed, 0)
        x = sample[1][:4]
        checks(t, sample)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        times = []
        for i in range(CFG["pilot_steps"]):
            sync(device)
            start = time.monotonic()
            t.next(bars, p)
            sync(device)
            times.append(time.monotonic() - start)
        live = np.tile(x, (CFG["evaluation_batch"] // len(x), 1, 1))
        model = t.models["prior"]
        encode(model, live)
        sync(device)
        start = time.monotonic()
        for _ in range(16):
            encode(model, live)
        sync(device)
        stream = (time.monotonic() - start) / 16
        # Measure evaluation work on legal training windows only. Never use
        # calibration or development predictions during preflight.
        timing = dict(
            calibration=p["fit"],
            single=p["fit"],
            opposite=p["fit"],
            scale=p["scale"],
            turn=timing_rows,
        )
        start = time.monotonic()
        training_point(model, bars, p)
        sync(device)
        fit_seconds = time.monotonic() - start
        start = time.monotonic()
        learned(model, bars, timing)
        sync(device)
        broad_seconds = time.monotonic() - start
        start = time.monotonic()
        turn_values(bars, timing, lambda x, ix: read_events(model, x, ix), True)
        sync(device)
        turn_seconds = time.monotonic() - start
        start = time.monotonic()
        checkpoint(t, root / f"seed-{seed}", token)
        writing = time.monotonic() - start
        if not all(t.audit[0]["arms"][arm]["delta_norm"] > 0 for arm in ARMS):
            raise ValueError("no movement")
        peak = (
            torch.cuda.max_memory_reserved(device) / GIB
            if device.type == "cuda"
            else 0.0
        )
        start = time.monotonic()
        # Cold replay deliberately advances its disposable trial one extra step.
        pilot_stream = t.stream
        pilot_end = {k: fingerprint(m) for k, m in t.models.items()}
        publish(root, t, x, raw_batch(bars, p, seed, t.i))
        packing = time.monotonic() - start
        speed = float(np.quantile(times[1:], 0.9))
        print(
            f"Pilot {seed}: four-arm update p90={speed:.3f}s, peak {peak:.2f} GiB, archive/replay {packing:.1f}s",
            flush=True,
        )
        return dict(
            initial=t.init,
            stream_hash=pilot_stream,
            pilot_end=pilot_end,
            complete_stream=planned_stream(seed, bars, p),
            first=t.trace[0],
            audit=t.audit[0],
            update_p90=speed,
            seconds=times,
            peak=peak,
            stream=stream,
            fit_seconds=fit_seconds,
            broad_seconds=broad_seconds,
            turn_seconds=turn_seconds,
            checkpoint=writing,
            packing=packing,
            parameters=sum(x.numel() for x in t.models["prior"].parameters()),
        )


def validate_budget():
    marks = CFG["marks"]
    if (
        marks != sorted(set(marks))
        or marks[0] != 0
        or marks[-1] != CFG["steps"]
        or any(step % CFG["per_epoch"] or step % CFG["save_every"] for step in marks)
        or CFG["steps"] != CFG["epochs"] * CFG["per_epoch"]
        or not set(CFG["retained_steps"] + [CFG["reference_step"], CFG["steps"] // 2])
        <= set(marks)
        or CFG["curve_lags"][0] != CFG["reference_step"]
        or not set(CFG["curve_lags"]) <= set(marks[1:-1])
        or not {CFG["reference_step"], CFG["steps"] // 2} <= set(CFG["retained_steps"])
        or CFG["curve_lags"] != sorted(set(CFG["curve_lags"]))
    ):
        raise ValueError("incompatible measurement or checkpoint schedule")


def budget(p, pilots):
    def high(k):
        return max(x[k] for x in pilots.values())

    n = len(CFG["seeds"])
    updates = n * (
        CFG["steps"] * high("update_p90")
        + CFG["steps"]
        // CFG["audit_every"]
        * max(x["seconds"][0] for x in pilots.values())
    )
    weights = len(ARMS) * (len(CFG["marks"]) - 1) + 1
    # Model measurements use the full panel at every point. Zero and
    # terminal scores are shared with the official decision.
    per_point = (
        high("broad_seconds")
        * max(len(p[k]) for k in ("single", "opposite", "calibration"))
        / len(p["fit"])
        + high("turn_seconds") * len(p["turn"]) / CFG["forecast_panel"]
    )
    reads = n * (
        weights * per_point
        + len(ARMS) * len(CFG["marks"]) * high("fit_seconds")
        + (len(ARMS) + 1)
        * (len(p["pairs"]) + CFG["synthetic_cases"])
        * 10
        / CFG["evaluation_batch"]
        * high("stream")
    )
    io = n * (
        (CFG["steps"] // CFG["save_every"]) * 6 * high("checkpoint")
        + 2 * high("packing")
    )
    estimate = (1.35 * (updates + reads + io) + 1200) / 3600
    print(
        f"{n} seeds x 4 arms x {CFG['steps']} updates. Estimate: updates {updates / 3600:.2f}h, "
        f"curves and encoding {reads / 3600:.2f}h, guarded formal estimate {estimate:.2f}h",
        flush=True,
    )
    if estimate > CFG["budget_hours"]:
        raise RuntimeError("estimated budget exceeded, no formal run")
    return dict(
        updates=updates,
        encode=reads,
        save=io,
        guarded_hours=estimate,
        points=len(CFG["marks"]),
        model_passes=n * weights,
    )


def fit(t, folder, token, bars, p, initial):
    if t.init != initial["initial"]:
        raise ValueError("initialization")
    if (folder / "latest.json").is_file():
        resume(t, folder, token)
    print(f"Seed {t.seed}: all four arms {t.i} -> {CFG['steps']}", flush=True)
    if not t.i:
        watch(t, p, bars)
    while t.i < CFG["steps"]:
        t.next(bars, p)
        if t.i == CFG["pilot_steps"] and (
            t.stream != initial["stream_hash"]
            or {k: fingerprint(m) for k, m in t.models.items()} != initial["pilot_end"]
        ):
            raise ValueError("preflight input mismatch")
        if t.i == 1 and t.trace[0] != initial["first"]:
            raise ValueError("pilot mismatch")
        if t.i == 1 or t.i % 32 == 0 or t.i == CFG["steps"]:
            log_step(t)
        if t.i in CFG["marks"]:
            watch(t, p, bars)
        if t.i % CFG["save_every"] == 0 or t.i == CFG["steps"]:
            checkpoint(t, folder, token)
    if t.stream != initial["complete_stream"]:
        raise ValueError("full training exposure changed")
    if t.trace[0] != initial["first"] or [v["step"] for v in t.history] != CFG["marks"]:
        raise ValueError("wrong training trace")


def run_all(work, device, bars, p, plan, token):
    review = work / "review"
    review.mkdir(exist_ok=True)
    reports, receipts = {}, {}
    # No development feedback is available before the entire update schedule.
    for seed in CFG["seeds"]:
        folder = work / f"seed-{seed}"
        folder.mkdir(exist_ok=True)
        t = Trial(seed, device)
        if (folder / "delivered.json").exists() and not (
            folder / "latest.json"
        ).exists():
            raise ValueError("delivered checkpoint missing")
        fit(t, folder, token, bars, p, plan["pilots"][str(seed)])
        verify_points(t)
        del t
    print("Both training streams complete. Replaying frozen weights only.", flush=True)
    fixed, truth, half = fixed_scores(bars, p, review)
    for seed in CFG["seeds"]:
        folder = work / f"seed-{seed}"
        folder.mkdir(exist_ok=True)
        key = str(seed)
        mark = folder / "delivered.json"
        t = Trial(seed, device)
        if mark.exists():
            note = read(mark)
            if note["plan"] != token or note["latest"] != read(folder / "latest.json"):
                raise ValueError("wrong delivery")
            resume(t, folder, token)
            if (
                t.i != CFG["steps"]
                or t.stream != plan["pilots"][key]["complete_stream"]
            ):
                raise ValueError("not complete")
            for f in seed_files(work, seed):
                check(f, note["results"][f.name])
            receipts[key] = note["archive"]
            check_receipt(work, receipts[key])
            reports[key] = read(review / f"score-{seed}.json")["scores"]
            print("Verified completed seed", seed, flush=True)
        else:
            resume(t, folder, token)
            verify_points(t)
            save(
                review / f"training-{seed}.json",
                dict(
                    initial=t.init,
                    logs=t.trace,
                    stream=t.stream,
                    audit=t.audit,
                    monitors=t.history,
                    step=t.i,
                    selection="last_only",
                ),
            )
            reports[key] = evaluate(t, bars, p, truth, half, review)
            measure(t, bars, p, truth, reports[key], review, token)
            if release() != plan["source"]["release"]:
                raise ValueError("code changed")
            receipts[key] = publish(work, t, raw_batch(bars, p, seed, 0)[1][:4])
            save(
                mark,
                dict(
                    plan=token,
                    latest=read(folder / "latest.json"),
                    archive=receipts[key],
                    results={f.name: stamp(f) for f in seed_files(work, seed)},
                ),
            )
        del t
    if verify(work)[1] != token:
        raise ValueError("plan changed")
    decision = decide(reports, fixed, p, plan)
    decision["challenge"] = validate_challenge(reports, p)
    decision["conclusions"]["attribution_supported"] = bool(
        decision["conclusions"]["all_exploratory_checks"]
        and decision["challenge"]["supported"]
    )
    decision["mandate"] = plan["mandate"]
    validate_completed(decision, plan)
    deliver_curves(work, p, reports, decision)
    export(work, receipts, decision)


def execute(work, cmd):
    device = device_setup()
    src = source(device)
    validate_budget()
    if (work / "complete.json").exists():
        done = read(work / "complete.json")
        locked_plan, token = verify(work)
        validate_completed(done, locked_plan)
        if token != done["plan"] or set(done["archives"]) != {
            str(k) for k in CFG["seeds"]
        }:
            raise ValueError("completion identity")
        for receipt in [done["review"], *done["archives"].values()]:
            check_receipt(work, receipt)
        print("Already complete. Packages verified.", flush=True)
        return
    locked = (work / "plan-receipt.json").is_file()
    if not locked and (cmd == "run" or any(work.glob("seed-*"))):
        raise ValueError("missing preflight receipt")
    runs, bars = market(work)
    free = shutil.disk_usage(work).free / GIB
    required = (
        CFG["free_disk_gib"]
        if not any(work.glob("seed-*"))
        else (5 if any(work.glob("seed-*/delivered.json")) else 9)
    )
    if free < required:
        raise OSError(f"Need {required} GiB free after cache, remaining {free:.1f}")
    print(
        "Verifying locked quote addresses and coverage, no model scores on development",
        flush=True,
    )
    p, base = prepare_market(runs, bars)
    if base["new_support"] != read(ROOT / "configs/extra.json"):
        raise ValueError("changed input or eligibility")
    extra = support(bars, p)
    if extra != read(ROOT / "configs/challenge.json"):
        raise ValueError("changed diagnostic addresses")
    print("Verified position and boundary controls", extra["coverage"], flush=True)
    base.update(source=src, challenge_support=extra)
    print(
        "Original opposed coverage remains insufficient. No promotion allowed.",
        flush=True,
    )
    print(
        "New support",
        {k: v for k, v in base["new_support"].items() if k != "exposure"},
        flush=True,
    )
    if locked:
        plan, token = verify(work)
        if (
            plan["source"] != src
            or plan["exposure"] != {k: digest(v) for k, v in p.items()}
            or any(plan[k] != v for k, v in base.items())
        ):
            raise ValueError("preflight identity changed")
        if cmd == "run":
            run_all(work, device, bars, p, plan, token)
        else:
            print(
                "Existing clock preflight verified. No training started.",
                plan["budget"],
                flush=True,
            )
        return
    print("Training coverage", base["market"], flush=True)
    sample = singles(runs, bars, "train", 575)[: CFG["forecast_panel"]]
    if len(sample) != CFG["forecast_panel"]:
        raise ValueError("missing forecast windows")
    timing_rows = np.asarray(
        [
            (i, -1, list(p["names"]).index(pr), int(bars["m"][i]) // 40320)
            for pr, i in sample
        ],
        dtype="i8",
    )
    pilots = {
        str(s): pilot(work, bars, p, base, s, device, timing_rows) for s in CFG["seeds"]
    }
    limits = budget(p, pilots)
    if release() != src["release"]:
        raise ValueError("code changed during preflight")
    bind(work, dict(**base, pilot=False, pilots=pilots, budget=limits), p)
    verify(work)
    print(
        "Clock preflight passed. No training started. No promotion allowed.",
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
            except Exception as issue:  # noqa: BLE001 - never mask the training failure
                print(
                    "Failed to export diagnostics. Keep work folder.",
                    repr(issue),
                    flush=True,
                )
            raise


if __name__ == "__main__":
    main()
