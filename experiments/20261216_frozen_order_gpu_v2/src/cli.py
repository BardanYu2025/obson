"""One exclusive writer. The only GPU operations are forward passes."""

import fcntl
import os
import platform
import shutil
import sys
from pathlib import Path

from .identity import CFG, SOURCE, check, read, release, revision, save, sha
from .parents import checked_archive, restore

BASE = Path("/root/autodl-tmp")
GIB = 2**30


def published():
    return dict(release=release(), commit=revision())


def device_setup():
    import numpy as np
    import torch

    if (np.__version__, torch.__version__.split("+")[0], torch.version.cuda) != (
        "2.3.3",
        "2.8.0",
        "12.8",
    ):
        raise ValueError("Use pinned dependencies")
    if not torch.cuda.is_available():
        raise ValueError("CUDA required")
    if os.getenv("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise ValueError("Use scripts/autodl.sh")
    device = torch.device("cuda", torch.cuda.current_device())
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    free, total = torch.cuda.mem_get_info(device)
    cap = min(0.88 * total, CFG["cap_gib"] * GIB)
    torch.cuda.set_per_process_memory_fraction(float(cap / total), device)
    print(
        f"CUDA {torch.cuda.get_device_name(device)} free {free / GIB:.2f} GiB, cap {cap / GIB:.2f} GiB"
    )
    return device, dict(
        python=platform.python_version(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        numpy=np.__version__,
        gpu=torch.cuda.get_device_name(device),
        capability=list(torch.cuda.get_device_capability(device)),
    )


def market(work, cmd):
    from .data import load_market, panels

    if "BABEL_CACHE" in os.environ:
        folder = Path(os.environ["BABEL_CACHE"])
    else:
        options = [
            BASE / k / "cache"
            for k in (
                "babel-event-memory-v3",
                "babel-position-memory-v1",
                "babel-reference-gpu-v2",
            )
        ]
        folder = next(
            (
                path
                for path in [work / "cache", *options]
                if (path / "catalog.json").exists()
            ),
            None,
        )
        if folder is None:
            if cmd != "preflight":
                raise ValueError("Original verified cache missing. Use preflight.")
            if shutil.disk_usage(work).free < 5 * GIB:
                raise OSError("Need 5 GiB free to rebuild cache")
            from .prepare import prepare

            folder = work / "cache"
            prepare(Path(os.getenv("BABEL_DATA", BASE / "tqdata_2015")), folder)
    runs, bars = load_market(folder)
    panel = panels(runs, bars)
    print(
        "Verified 512 PCA windows, high 225/1898, low 236/1880 (calibration/development)"
    )
    return folder.resolve(), bars, panel


def run(work, folder, cmd, identity):
    import torch

    from .diagnose import execute_seed, receipt
    from .export import completed, deliver

    plan = work / "plan.json"
    token = work / "plan-receipt.json"
    if (work / "complete.json").exists():
        if read(plan)["source"] != identity:
            raise ValueError("Wrong release")
        return completed(work)
    if cmd == "run" and not token.is_file():
        raise ValueError("Preflight required before run")
    if token.exists():
        check(plan, read(token))
    elif (work / "records").exists():
        raise ValueError("Unbound records")
    device, env = device_setup()
    cache, bars, cohorts = market(work, cmd)
    if shutil.disk_usage(work).free < GIB:
        raise OSError("Need 1 GiB free after cache")
    spec = dict(
        source=identity,
        environment=env,
        protocol=CFG,
        archive_directory=str(folder),
        cache=str(cache),
        archives={k: v["sha256"] for k, v in SOURCE["archives"].items()},
        checks={},
    )
    if token.exists():
        other = read(plan)
        if {**other, "checks": {}} != spec:
            raise ValueError("Environment, release or path changed since preflight")
    bound = sha(plan) if cmd == "run" else None
    for seed in CFG["seeds"]:
        models, witness = restore(folder, seed, device)
        name = f"{seed}_witness"
        if token.exists() and other["checks"][name] != witness:
            raise ValueError(f"Changed witness replay for seed {seed}")
        spec["checks"][name] = witness
        print(
            f"Seed {seed}: initial and trained fingerprints, H/U/OHLC exact; gradients disabled"
        )
        spec["checks"].update(execute_seed(work, bars, cohorts, seed, models, bound))
        del models
    if published() != identity:
        raise ValueError("Release changed during run")
    if token.exists() and read(plan) != spec:
        raise ValueError("Preflight replay mismatch")
    print(f"Peak reserved {torch.cuda.max_memory_reserved(device) / GIB:.2f} GiB")
    if cmd == "preflight":
        if not token.exists():
            save(plan, spec)
            save(token, receipt(plan))
        print(
            "Preflight passed. No development scoring or training. Plan SHA256",
            sha(plan),
        )
        return
    if sha(plan) != bound:
        raise ValueError("Plan changed")
    deliver(work, folder)


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in ["verify", "preflight", "run"]:
        raise SystemExit("Use verify, preflight or run")
    cmd = sys.argv[1]
    identity = published()
    print("Release", identity)
    folder = Path(
        os.getenv("BABEL_PARENTS", BASE / "babel-reference-gpu-v2/download")
    ).resolve()
    problems = []
    for seed in CFG["seeds"]:
        try:
            checked_archive(folder, seed)
        except (ValueError, OSError) as error:
            problems.append(str(error))
    if problems:
        raise SystemExit(
            "\n".join(problems)
            + "\nUse the original download directory (BABEL_PARENTS). No training will be started."
        )
    if cmd == "verify":
        print("Both parent archives verified. Tensor replay is part of preflight.")
        return
    work = Path(os.getenv("BABEL_WORK", BASE / "babel-frozen-order-gpu-v2")).resolve()
    if (
        work.name != "babel-frozen-order-gpu-v2"
        or work == folder
        or folder.is_relative_to(work)
        or work.is_relative_to(folder)
    ):
        raise ValueError("Use a separate babel-frozen-order-gpu-v2 directory")
    work.mkdir(parents=True, exist_ok=True)
    with (work / "writer.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("This diagnostic is already running")
        try:
            run(work, folder, cmd, identity)
        except BaseException as exc:
            import time

            save(
                work / f"interrupted-{time.time_ns()}.json",
                dict(command=cmd, reason=repr(exc), source=identity),
            )
            raise


if __name__ == "__main__":
    main()
