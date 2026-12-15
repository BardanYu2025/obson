"""Lock the work directory and charge the active job, excluding time between commands."""

import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from .identity import CFG, read, release, revision, save


def main():
    if sys.argv[1:] not in (["preflight"], ["run"]):
        raise SystemExit("Expected preflight or run")
    experiment = release()
    revision()
    work = Path(os.environ.get("BABEL_WORK", "/root/autodl-tmp/babel-position-memory-v1")).resolve()
    if not work.is_absolute() or work.name != "babel-position-memory-v1":
        raise SystemExit("Use a dedicated babel-position-memory-v1 folder")
    work.mkdir(exist_ok=True, parents=True)
    with (work / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Already running. See the existing log.")
        ledger = work / "budget.json"
        if ledger.exists():
            record = read(ledger)
            if record["release"] != experiment:
                raise SystemExit("Different release")
            used = record["charged"]
        else:
            if any(f.name != ".lock" for f in work.iterdir()):
                raise SystemExit("Unrecognized work directory")
            used = 0.0
        if sys.argv[1] == "run" and not (work / "plan-receipt.json").exists():
            raise SystemExit("Preflight required")
        seconds = CFG["seconds"] - used
        if not 30 < seconds <= CFG["seconds"]:
            raise SystemExit("No active budget left. Keep checkpoints.")
        start = time.monotonic()

        def charge(buffer):
            save(
                ledger,
                dict(
                    release=experiment,
                    charged=min(CFG["seconds"], used + time.monotonic() - start + buffer),
                ),
            )

        charge(10)
        child = subprocess.Popen(
            [
                sys.executable,
                "-B",
                "-m",
                "src.cli",
                sys.argv[1],
                str(work),
                str(start + seconds - 20),
                str(lock.fileno()),
            ],
            start_new_session=True,
            pass_fds=(lock.fileno(),),
        )

        def stop(*_):
            if child.poll() is None:
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            raise KeyboardInterrupt("Interrupted or out of active time")

        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, stop)
        try:
            while child.poll() is None:
                if time.monotonic() - start >= seconds - 15:
                    stop()
                try:
                    child.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    charge(10)
            return child.returncode
        finally:
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            if child.poll() is None:
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    child.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
            charge(0)


if __name__ == "__main__":
    sys.exit(main())
