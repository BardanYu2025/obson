"""Monthly contract training window arithmetic. No neural imports or inference."""

import argparse
import json
import hashlib
from pathlib import Path
import numpy as np
from .market import panel, digest, ROOT
from .relative import relative, restore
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
    stats = []
    for i in range(0, len(address), 64):
        q = bars["x"][address[i : i + 64, None] + np.arange(1, 513), :4]
        x = relative(q)
        r = x[..., 0] + x[..., 1]
        c = np.cumsum(r, axis=1)
        a = (np.arcsinh(x[..., 2]) - np.arcsinh(x[..., 3])) / 2
        residual = (c - a).reshape(len(q), 32, 16)
        offsets = residual.mean(2).std(1)
        intra = residual.std(2)
        # Price target witness eta=0. Identity coupling for the other coordinates.
        # Two independent calculations of every one of the 497 centered paths.
        direct = 10000 * np.log(q[..., 3] / q[:, :1, 0])

        def moving(y):
            m = np.lib.stride_tricks.sliding_window_view(y, 16, axis=1)
            return m - m.mean(-1, keepdims=True)

        delta = np.max(np.abs(moving(c) - moving(direct)), axis=(1, 2))
        fields = np.stack(
            [c, np.arcsinh(x[..., 2]), np.arcsinh(x[..., 3]), np.arcsinh(x[..., 0])], -1
        )
        saved = np.frombuffer(fields.tobytes(), dtype="<f8").reshape(fields.shape)
        gap = np.sinh(saved[..., 3])
        body = np.diff(saved[..., 0], axis=1, prepend=0.0) - gap
        back = restore(
            np.stack([gap, body, *np.sinh(saved[..., 1:3]).transpose(2, 0, 1)], -1),
            q[:, 0, 0],
        )
        if (
            not np.all(np.isfinite(delta))
            or np.any(delta >= 1e-8)
            or not np.array_equal(np.rint(back * 10000), np.rint(q * 10000))
        ):
            raise ValueError("arithmetic witness")
        stats.append(np.stack((offsets, np.sqrt((intra**2).mean(1)), delta), 1))
    x, y, err = np.concatenate(stats).T
    return dict(
        windows=len(address),
        intervals=len(address) * 497,
        fields=len(address) * 2048,
        old_necessary_condition_violations=[
            int((x > np.sqrt(2) + 1e-7).sum()),
            int((y > np.sqrt(2) + 1 + 1e-7).sum()),
        ],
        old_medians=[float(np.median(x)), float(np.median(y))],
        quote_changes=0,
        max_centered_error=float(err.max()),
        release=digest(file),
        network=False,
        split="train",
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
