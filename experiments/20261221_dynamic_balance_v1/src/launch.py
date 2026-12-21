"""One locked synthetic screen. Parallel independent jobs on CPU only."""

import sys
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from .identity import ROOT, seal, CFG


def launch(spec):
    tag = "-".join(str(k) for k in spec)
    with (ROOT / "runs" / (tag + ".log")).open("x") as f:
        subprocess.run(
            [sys.executable, "-B", "-m", "src.execute", *map(str, spec)],
            stdout=f,
            stderr=subprocess.STDOUT,
            check=True,
        )
    print(tag, "done", round(time.monotonic() - START), flush=True)


if __name__ == "__main__":
    seal()
    START = time.monotonic()
    c = CFG["screen"]
    (ROOT / "runs").mkdir(exist_ok=True)
    launch(["base"])
    with ThreadPoolExecutor(max_workers=5) as ex:
        list(ex.map(launch, product(["schedule"], c["scenes"])))
        list(ex.map(launch, product(["trial"], c["policies"], c["seeds"], c["scenes"])))
    with (ROOT / "runs/verdict.json").open("x") as f:
        subprocess.run([sys.executable, "-B", "-m", "src.judge"], stdout=f, check=True)
