"""Monthly contract training window arithmetic. No neural imports or inference."""

import argparse
import json
import hashlib
from pathlib import Path
import numpy as np
from .market import panel, digest, ROOT

from .subset import schedule


def assess(folder):
    file = ROOT / "release.json"
    for k, v in json.loads(file.read_text())["files"].items():
        if digest(ROOT / k) != v:
            raise ValueError(k)
    bars, _, rows = panel(folder)
    spec = json.loads((ROOT / "configs/input.json").read_text())
    table = schedule(rows, spec)
    if (
        hashlib.sha256(table.tobytes()).hexdigest()
        != json.loads((ROOT / "configs/parent.json").read_text())["scheduled"]
    ):
        raise ValueError("wrong branch addresses")
    address = np.unique(table[4096:])
    center = 256
    stats = {}
    for dist in (9, 16, 32, 64, 128, 192, 255):
        # Bars at offsets +/-dist relative to the middle of the newer window.
        indices = address + center + 1
        q = bars["x"][
            indices[:, None] + np.array([-dist - 1, -dist, dist - 1, dist]), 3
        ]
        a, b, c, d = np.rint(q * 10000).astype(np.int64).T
        if min(a.min(), b.min(), c.min(), d.min()) <= 0:
            raise ValueError("invalid close")
        # Python integer products, no overflow.
        comp = [
            int(d0) * int(a0) - int(b0) * int(c0)
            for a0, b0, c0, d0 in zip(a, b, c, d, strict=True)
        ]
        stats[str(dist)] = [
            sum(v < 0 for v in comp),
            sum(v == 0 for v in comp),
            sum(v > 0 for v in comp),
        ]
    return dict(
        release=digest(file),
        windows=len(address),
        network=False,
        split="train",
        later_minus_earlier=stats,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    output = assess(args.cache)
    out = ROOT / "runs" / "math"
    out.mkdir(exist_ok=False, parents=True)
    (out / "results.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n"
    )
    print(output)
