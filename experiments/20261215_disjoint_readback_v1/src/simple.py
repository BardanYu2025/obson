"""Question-specific arithmetic references. No model fitting."""

from pathlib import Path
import sys
import json
import hashlib
import numpy as np
from .market import choose, C
from .pool import addresses


def code(price, levels):
    uniq, rev = np.unique(price, return_inverse=True)
    return np.rint((levels - 1) * rev / max(len(uniq) - 1, 1)).astype("u1")


def pair_times(h, c, idx):
    # High and close have to share an ordinal axis to construct a sensible reference
    # to duration. Here duration is measured using the two close extrema instead.
    high = h[idx].argmax(1)
    close = c[idx].astype("f8")
    mid = (close.max(1) + close.min(1)) / 2
    stay = [
        max(np.diff(np.flatnonzero(np.r_[True, row <= value, True]))) - 1
        for row, value in zip(close, mid)
    ]
    return [high[0] - high[1], stay[0] - stay[1]]


def study(runs, bars, split):
    lines = []
    for prod, block, offset, _, _ in addresses(runs, bars, 1, split):
        x = bars[offset : offset + 512]["x"][:, :4]
        pair = choose(x, offset)
        if pair is None:
            continue
        a, b, n = pair
        idx = np.array([a, b])[:, None] + np.arange(n)
        y = x[idx]
        mid = (y[0, :, 1].max() + y[0, :, 2].min()) / 2
        span = [
            max(np.diff(np.flatnonzero(np.r_[True, row <= mid, True]))) - 1
            for row in y[:, :, 3]
        ]
        first = y[:, :, 1].argmax(1)
        target = [first[0] - first[1], span[0] - span[1]]
        hc = code(x[:, 1], 16) * 16 + code(x[:, 3], 16)
        hh = code(x[:, 1], 256)
        cc = code(x[:, 3], 256)
        assert hh.nbytes == cc.nbytes == hc.nbytes == 512
        fs = [
            target,
            pair_times(hh, hh, idx),
            pair_times(cc, cc, idx),
            pair_times(hc // 16, hc % 16, idx),
            [a - b, a - b],
        ]
        lines.append(np.sign(fs))
    arr = np.stack(lines)
    out = {}
    for j, k in enumerate(("high", "duration")):
        sub = arr[arr[:, 0, j] != 0, :, j]
        out[k] = dict(
            n=len(sub),
            seen_first=float((sub[:, 0] < 0).mean()),
            scores={
                name: float(0.5 + 0.5 * np.mean(sub[:, 0] * sub[:, i]))
                for i, name in enumerate(
                    ["truth", "high_only", "close_only", "high_close", "absolute_time"]
                )
            },
        )
    return out


def main():
    folder = Path(sys.argv[1])
    for f, h in C["cache"].items():
        with (folder / f).open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == h
    runs = json.loads((folder / "catalog.json").read_text())["runs"]
    bars = np.memmap(
        folder / "bars.bin", mode="r", dtype=[("m", "<i4"), ("x", "<f8", 7)]
    )
    res = {part: study(runs, bars, part) for part in ("train", "development")}
    with Path(sys.argv[2]).open("x") as f:
        json.dump(res, f, indent=2, allow_nan=False)
    print(res)


if __name__ == "__main__":
    main()
