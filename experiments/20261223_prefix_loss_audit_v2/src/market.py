"""Only train-range arithmetic. No torch or network calls."""

from .identity import CFG, SOURCE, read, sha, emit
import os
from pathlib import Path
import numpy as np


def train():
    folder = Path(os.environ["BABEL_CACHE"])
    for p, h in SOURCE["cache"].items():
        if sha(folder / p) != h:
            raise ValueError(f"Cache integrity: {folder / p}")
    info = read(folder / "catalog.json")
    if (info["inputs"], info["design"]) != (
        SOURCE["inputs_hash"],
        SOURCE["design_hash"],
    ):
        raise ValueError("Clock or source changed")
    bars = np.memmap(
        folder / "bars.bin", mode="r", dtype=[("m", "<i4"), ("x", "<f8", 7)]
    )
    ids = [
        j
        for p, _, period, split, start, count in info["runs"]
        if period == 1 and split == "train"
        for j in range(start, start + count - 511, 512)
    ]
    assert len(set(ids)) == len(ids) == CFG["windows"]
    return bars, ids


def main():
    from .identity import verify

    rev = verify()
    bars, ids = train()

    def batches():
        for j in range(0, len(ids), 256):
            x = np.array(ids[j : j + 256])[:, None] + np.arange(512)
            assert np.all(bars["m"][x] < np.datetime64("2022-10-01", "m").astype(int))
            yield np.log(bars["x"][x, :4]) * 1e4

    move = []
    ranges = []
    for p in batches():
        d = np.abs(np.diff(p[:, :, 3], axis=1))
        move.append(d[d > 0])
        ranges.append(p[:, :, 1].max(1) - p[:, :, 2].min(1))
    ranges = np.concatenate(ranges)
    unit = float(np.median(np.concatenate(move)))
    R = max(1.0, float(np.median(ranges)) / unit)
    # Zero-motion arithmetic comparator, and a separate synthetic fixed 50 bp shift.
    hist = {
        k: np.zeros(7)
        for k in ("first_open", "oldest64", "newest64", "adjacent", "shift50")
    }
    for p in batches():
        e = abs(p - p[:, 0, 0, None, None]) / unit
        for key, a in [
            ("first_open", e),
            ("oldest64", e[:, :64]),
            ("newest64", e[:, -64:]),
            ("adjacent", abs(np.diff(p[:, :, 3], axis=1)) / unit),
            ("shift50", np.full(len(p), 50 / unit)),
        ]:
            u = a[a > 0]
            old = (1 + u) ** -2
            new = np.where(u <= 1, old, 0.25 * np.minimum(1, (1 + R) / (1 + u)) ** 2)
            assert (new >= old - 1e-13).all()
            hist[key] += np.array(
                [
                    a.size,
                    len(u),
                    (u > 1).sum(),
                    (u > R).sum(),
                    old.sum(),
                    new.sum(),
                    (old < 0.01).sum(),
                ]
            )
    data = {
        "source": rev,
        "train": len(ids),
        "unit_bp": unit,
        "range_bp_10_50_90": np.quantile(ranges, [0.1, 0.5, 0.9]).tolist(),
        "radius": R,
        "columns": [
            "all",
            "nonzero",
            "above_one",
            "above_R",
            "old_slope_sum",
            "candidate_slope_sum",
            "old_under_1pct",
        ],
        "proxy": {k: v.tolist() for k, v in hist.items()},
    }
    print(data, flush=True)
    emit("arithmetic.json", data)


if __name__ == "__main__":
    main()
