"""Bound installation, data preparation, child GPU work and package subprocesses on AutoDL/Linux."""

import argparse
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from .budget import DEFAULT_WORK, bind_work, budget_stop, open_clock
from .common import DESIGN, ROOT, release


def signal_group(child, sig):
    try:
        os.killpg(child.pid, sig)
    except ProcessLookupError:
        pass


def bounded_process(cmd, work, deadline):
    remaining = max(0.0, deadline - time.time())
    limit = time.monotonic() + remaining
    grace = DESIGN["grace_seconds"]
    if remaining <= grace:
        budget_stop(
            work, "The original time window has expired or entered its shutdown reserve"
        )
        return 124
    child = subprocess.Popen(cmd, cwd=ROOT, start_new_session=True)

    def forward(_sig, _frame):
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, forward)
    expired = False
    try:
        try:
            code = child.wait(timeout=max(0.0, limit - time.monotonic() - grace))
        except subprocess.TimeoutExpired:
            expired = True
            code = 124
            signal_group(child, signal.SIGTERM)
            try:
                child.wait(timeout=max(0.0, limit - time.monotonic()))
            except subprocess.TimeoutExpired:
                pass
        except KeyboardInterrupt:
            signal_group(child, signal.SIGTERM)
            try:
                child.wait(timeout=max(0.0, min(grace, limit - time.monotonic())))
            except subprocess.TimeoutExpired:
                pass
            raise
    finally:
        # A worker that exits while a clean-restore child is still alive must not leak GPU work.
        signal_group(child, signal.SIGKILL)
        child.wait()
        signal.signal(signal.SIGTERM, previous)
    if expired:
        budget_stop(work, "Original 24-hour clock reached its shutdown reserve")
    return code


def main():
    started = time.time()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=("prepare", "preflight", "run", "evaluate", "confirm", "restore"),
    )
    parser.add_argument("--work", default=DEFAULT_WORK)
    parser.add_argument("--data")
    parser.add_argument("--reuse-prepared")
    parser.add_argument("--package")
    parser.add_argument("--confirm-if-qualified", action="store_true")
    args = parser.parse_args()
    worker = ["bash", str(ROOT / "scripts/worker.sh"), *sys.argv[1:]]
    if args.action == "restore":
        return subprocess.call(worker, cwd=ROOT)
    work = Path(args.work).resolve()
    work.mkdir(exist_ok=True, parents=True)
    with (work / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        seal = release()
        bind_work(work, seal)
        clock = open_clock(work, seal, started)
        print(
            f"96G trial: {(clock['deadline_unix'] - time.time()) / 3600:.2f} hours remaining on the original clock; output {work}",
            flush=True,
        )
        return bounded_process(worker, work, clock["deadline_unix"])


if __name__ == "__main__":
    sys.exit(main())
