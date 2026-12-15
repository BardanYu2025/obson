"""Single-writer AutoDL entry. Only run can perform formal training."""

import argparse
import fcntl
import gc
import json
import os
import shutil
import signal
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
import pyarrow
import torch

from .common import DESIGN as D
from .common import ROOT, release, release_commit, save_json, sha
from .data import Market
from .diagnostics import interventions, isolation, paired_summary
from .evaluate import evaluate
from .package import export, restore
from .same_window import finish
from .panel import panel
from .prepare import prepare
from .topics import Sampler
from .train import (
    calibration,
    create,
    fingerprint,
    recover,
    snapshot,
    train,
    update,
    witness,
    witness_batch,
)
from .transfer import support, transfer

GIB = 2**30


def market(work, root):
    cache = work / "cache"
    frozen = json.loads((ROOT / "configs/qualified.json").read_text())
    if not (cache / "catalog.json").exists():
        if not root.is_dir() or root.name != "tqdata_2015":
            raise ValueError("Set BABEL_DATA to the single tqdata_2015 root")
        print("Checking sealed raw inputs and preparing market cache", flush=True)
        prepare(root, cache)
    if sha(cache / "catalog.json") != frozen["catalog_sha256"]:
        raise ValueError("Cache differs from frozen catalog")
    m = Market(cache)
    return m


def data_check(m, work):
    expected = json.loads((ROOT / "configs/support.json").read_text())["counts"]
    from .challenges import inventory

    parts = {k: panel(m, k) for k in ("train", "development")}
    counts = support(parts["train"], parts["development"])
    challenge_counts = {k: inventory(m, v) for k, v in parts.items()}
    if json.loads((ROOT / "configs/challenges.json").read_text()) != challenge_counts:
        raise ValueError("New question support changed")
    if counts != expected:
        raise ValueError("Changed transfer samples")
    source = dict(
        catalog=m.receipt,
        release=release(),
        coverage=counts,
        questions=challenge_counts,
    )
    if (work / "source.json").exists() and json.loads(
        (work / "source.json").read_text()
    ) != source:
        raise ValueError("Work directory belongs to another release")
    save_json(work / "source.json", source)
    print(
        "Verified market and conditional test",
        counts["eligible"],
        "queries. Class counts",
        counts["classes"],
        flush=True,
    )


def device_setup():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("AutoDL CUDA BF16 required")
    if (
        torch.__version__.split("+")[0],
        np.__version__,
        pyarrow.__version__,
        torch.version.cuda,
    ) != ("2.8.0", "2.3.3", "26.0.1", "12.8"):
        raise RuntimeError("Pinned package mismatch; see scripts/install.sh")
    dev = torch.device("cuda", torch.cuda.current_device())
    free, total = torch.cuda.mem_get_info(dev)
    cap = min(total * 0.88, 84 * GIB)
    torch.cuda.set_per_process_memory_fraction(cap / total, dev)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    print(
        f"CUDA {torch.cuda.get_device_name(dev)} total={total / GIB:.1f} free={free / GIB:.1f} allocator cap={cap / GIB:.1f} GiB",
        flush=True,
    )
    return dev, cap


def trial(arm, seed, size, device, sampler, cal, work):
    torch.cuda.reset_peak_memory_stats(device)
    model, opt = create(arm, seed, device)
    initial = fingerprint(model)
    invariant = isolation(model, sampler, device)
    times = []
    for step in [1, 2, 3]:
        torch.cuda.synchronize(device)
        start = time.monotonic()
        log, _ = update(model, opt, sampler, step, size, cal, device, audit=step == 3)
        torch.cuda.synchronize(device)
        times.append(time.monotonic() - start)
    sample = witness_batch(sampler, device)
    expected = witness(model.eval(), sample)
    with tempfile.TemporaryDirectory(dir=work) as d:
        path = Path(d)
        rec = snapshot(path, model, opt, initial, 3, "00" * 32)
        del model, opt
        model, opt = create(arm, seed, device)
        recover(path, model, opt, initial, device)
        for val, ref in zip(witness(model.eval(), sample), expected, strict=True):
            torch.testing.assert_close(val, ref, rtol=2e-5, atol=2e-5)
        disk = (path / rec["file"]).stat().st_size
    peak = torch.cuda.max_memory_reserved(device)
    print(
        f"{arm}-{seed} micro={size} full update={times[1]:.3f}s audit={times[2]:.3f}s peak reserved={peak / GIB:.2f} GiB",
        flush=True,
    )
    print(
        f"{arm}-{seed} audit structure/middle/price gradient norms={np.sqrt(np.diag(log['weighted_gram'])).round(5).tolist()} "
        f"before={np.round(log['loss'], 5).tolist()} after={np.round(log['after_same_batch'], 5).tolist()} "
        f"score coverage={log['score_gradient_coverage']} single/full price={log['price_single_full']} "
        f"isolated-path audit={log['price_gradients']}",
        flush=True,
    )
    return initial, dict(
        seconds=times,
        peak=peak,
        allocated=torch.cuda.max_memory_allocated(device),
        checkpoint_bytes=disk,
        audit=log,
        invariance=invariant,
    )


def preflight(sampler, work, identity, device, cap):
    path = work / "plan.json"
    if path.exists():
        plan = json.loads(path.read_text())
        seal = work / "plan-receipt.json"
        if not seal.is_file() and not any(
            (work / f"{arm}-{seed}").exists()
            for arm in D["arms"]
            for seed in D["seeds"]
        ):
            path.replace(work / f"unconfirmed-plan-{time.time_ns()}.json")
            return preflight(sampler, work, identity, device, cap)
        if not seal.is_file() or json.loads(seal.read_text())["sha256"] != sha(path):
            raise ValueError("Plan receipt missing or modified")
        if (
            plan["steps"] != D["updates"]
            or plan["arms"] != D["arms"]
            or plan["seeds"] != D["seeds"]
            or plan["micro"] not in (4, 8, 16)
        ):
            raise ValueError("Invalid locked plan")
        if plan["identity"] != identity:
            raise ValueError("Source, device family or plan changed")
        print("Using locked plan", plan["micro"], flush=True)
        return plan
    if any(
        (work / f"{arm}-{seed}").exists() for arm in D["arms"] for seed in D["seeds"]
    ):
        raise RuntimeError("Plan missing for existing runs")
    if shutil.disk_usage(work).free < 12 * GIB:
        raise OSError("Fresh run requires 12 GiB available after cache")
    from .train import steps_to_hash

    if steps_to_hash(sampler, D["updates"]) != D["expected_exposure_sha256"]:
        raise ValueError("Address stream differs from release")
    print("Calibrating shared trunk on training data, no weight updates", flush=True)
    cal = calibration(sampler, device)
    print("Training-only calibration", cal, flush=True)
    initial = {}
    profiles = {}
    for size in (16, 8, 4):
        try:
            for arm in D["arms"]:
                gc.collect()
                torch.cuda.empty_cache()
                name = arm + "-42"
                initial[name], profiles[arm] = trial(
                    arm, 42, size, device, sampler, cal, work
                )
            if max(x["peak"] for x in profiles.values()) < 0.94 * cap:
                break
            print("Insufficient memory margin; trying smaller microbatch", flush=True)
        except torch.cuda.OutOfMemoryError:
            print(
                "CUDA out of memory in preflight, reducing common microbatch",
                flush=True,
            )
    else:
        raise RuntimeError("No qualified common microbatch including gradient audit")
    for arm in D["arms"]:
        net, _ = create(arm, 43, torch.device("cpu"))
        initial[arm + "-43"] = fingerprint(net)
        del net
    if any(
        initial[f"rank-{s}"]["common"] != initial[f"event-{s}"]["common"]
        for s in D["seeds"]
    ):
        raise RuntimeError("Unmatched initialization")
    hours = (
        sum((v["seconds"][1] * 255 + v["seconds"][2]) / 256 for v in profiles.values())
        * 2
        * D["updates"]
        / 3600
    )
    plan = dict(
        identity=identity,
        micro=size,
        calibration=cal,
        initial=initial,
        profiles=profiles,
        train_hours_estimate=hours,
        steps=D["updates"],
        arms=D["arms"],
        seeds=D["seeds"],
    )
    save_json(path, plan)
    save_json(work / "plan-receipt.json", dict(sha256=sha(path)))
    print(
        f"Locked four runs of {D['updates']}, common micro={size}. Rough update time {hours:.1f}h before saving, evaluation and export.",
        flush=True,
    )
    return plan


def matrix(action, work, sampler, plan, dev):
    results = {}
    semantics = {}
    answers = {}
    hashes = {}
    for seed in D["seeds"]:
        for arm in D["arms"]:
            name = f"{arm}-{seed}"
            folder = work / name
            ident = dict(arm=arm, seed=seed, plan=sha(work / "plan.json"))
            mark = folder / "complete.json"
            if not mark.exists():
                net, digest = train(folder, ident, plan, sampler, dev, action != "run")
                if hashes and digest != next(iter(hashes.values())):
                    raise ValueError("Sample stream mismatch")
                save_json(folder / "diagnostics.json", interventions(net, sampler, dev))
                dest = folder / "dev"
                evaluate(sampler.m, net, dev, dest)
                print(
                    name,
                    "Frozen evaluation of 64 and 512 bars, including untrained encoder",
                    flush=True,
                )
                transfer(sampler.m, net, dev, dest, seed, plan["initial"][name])
                gc.collect()
                torch.cuda.empty_cache()
                receipt = export(folder, net, sampler, dev)
                del net
                save_json(
                    mark,
                    dict(
                        identity=ident,
                        exposure=digest,
                        archive=receipt["sha256"],
                        reports={
                            f.name: sha(f)
                            for f in dest.iterdir()
                            if not f.name.startswith(".")
                        },
                    ),
                )
            done = json.loads(mark.read_text())
            archive = work / "download" / (name + ".tar.gz")
            receipt = json.loads(Path(str(archive) + ".json").read_text())
            rec = json.loads((folder / "latest.json").read_text())
            if rec["exposure"] != D["expected_exposure_sha256"]:
                raise ValueError("Address trace changed")
            if (
                ident != done["identity"]
                or done["archive"] != sha(archive)
                or done["archive"] != receipt["sha256"]
                or not receipt["clean_restore"]
                or rec["identity"] != ident
                or rec["step"] != D["updates"]
                or sha(folder / rec["file"]) != rec["sha256"]
                or receipt["checkpoint"] != rec["sha256"]
                or done["exposure"] != rec["exposure"]
            ):
                raise ValueError("Completed run identity mismatch")
            for f, h in done["reports"].items():
                if sha(folder / "dev" / f) != h:
                    raise ValueError("Development output changed")
            hashes[name] = done["exposure"]
            results[name] = json.loads((folder / "dev/metrics.json").read_text())
            semantics[name] = json.loads((folder / "dev/transfer.json").read_text())
            with np.load(folder / "dev/answers.npz", allow_pickle=False) as data:
                answers[name] = dict(data)
            print("Verified", name, flush=True)
    decision = paired_summary(results, semantics, answers, hashes)
    save_json(work / "decision.json", decision)
    print("Running CPU-only matched review", flush=True)
    del answers, results, semantics
    finish(work, sampler.m, release())
    print(
        "Development complete. Event readout / search:",
        decision["process"]["primary_64"],
        decision["search_gain"],
        flush=True,
    )


def interruption(work, err):
    # No overwritten weights. Hard links keep the last verified checkpoint after rotation.
    folder = work / "download" / ("interrupted-" + str(time.time_ns()))
    folder.mkdir(parents=True)
    kept = []
    for seed in D["seeds"]:
        for arm in D["arms"]:
            name = f"{arm}-{seed}"
            run = work / name
            if (run / "complete.json").exists() or not (run / "latest.json").is_file():
                continue
            rec = json.loads((run / "latest.json").read_text())
            src = run / rec["file"]
            if (
                rec["file"] == f"step-{rec['step']}.pt"
                and src.is_file()
                and not src.is_symlink()
                and sha(src) == rec["sha256"]
            ):
                link = folder / (name + "-" + src.name)
                os.link(src, link)
                kept.append(
                    dict(
                        name=name,
                        file=link.name,
                        sha256=rec["sha256"],
                        step=rec["step"],
                    )
                )
    save_json(
        folder / "reason.json",
        dict(
            status="interrupted",
            error=str(err),
            traceback=traceback.format_exc(),
            checkpoints=kept,
        ),
    )
    print("Interrupted; diagnostic and available checkpoints", folder, flush=True)


def stopped(*args):
    raise KeyboardInterrupt("SIGTERM")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action",
        choices=[
            "prepare",
            "preflight",
            "run",
            "evaluate",
            "export",
            "restore",
            "audit",
        ],
    )
    parser.add_argument("--directory", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.action == "restore":
        if args.directory is None:
            raise ValueError("Need a trusted, unpacked own checkpoint")
        return restore(args.directory, device_setup()[0])
    work = Path(
        os.environ.get("BABEL_WORK", "/root/autodl-tmp/babel-event-memory-v3")
    ).resolve()
    data = Path(os.environ.get("BABEL_DATA", "/root/autodl-tmp/tqdata_2015")).resolve()
    if work == data or data in work.parents or ROOT == work or ROOT in work.parents:
        raise ValueError("Use a separate output directory")
    work.mkdir(exist_ok=True, parents=True)
    with (work / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Already running. No additional worker started.")
        identity = dict(release=release(), commit=release_commit())
        print("Release", identity, "work", work, flush=True)
        (work / "download").mkdir(exist_ok=True)
        if work == Path("/root/autodl-tmp/babel-event-memory-v3"):
            link = work.parent / "download" / work.name
            link.parent.mkdir(exist_ok=True)
            if not os.path.lexists(link):
                link.symlink_to(work / "download", target_is_directory=True)
            if link.resolve() != work / "download":
                print("Other download directory exists. Using only", work / "download")
        signal.signal(signal.SIGTERM, stopped)
        try:
            if args.action == "audit":
                if not (work / "decision.json").is_file():
                    raise RuntimeError(
                        "Audit needs all four finished runs and decision.json"
                    )
                return finish(work, Market(work / "cache"), identity["release"])
            m = market(work, data)
            data_check(m, work)
            sampler = Sampler(m)
            print(
                "Free space after cache",
                round(shutil.disk_usage(work).free / GIB, 2),
                "GiB",
            )
            if args.action == "prepare":
                return
            dev, cap = device_setup()
            identity.update(
                catalog=m.receipt,
                capability=list(torch.cuda.get_device_capability(dev)),
                torch=str(torch.__version__),
                cuda=torch.version.cuda,
            )
            if (
                args.action in ("evaluate", "export")
                and not (work / "plan.json").exists()
            ):
                raise RuntimeError("Plan missing")
            plan = preflight(sampler, work, identity, dev, cap)
            if args.action == "preflight":
                return
            matrix(args.action, work, sampler, plan, dev)
        except (Exception, KeyboardInterrupt) as err:
            try:
                interruption(work, err)
            except Exception as problem:
                print(
                    "Could not preserve extra interruption record", problem, flush=True
                )
            raise


if __name__ == "__main__":
    main()
