"""Arithmetic only, with locked training panels. No neural dependency."""

import sys
from pathlib import Path
import numpy as np
from .identity import ROOT, verify, sha, read, emit


def summary(x):
    s = (
        (x[:, :, 1] - x[:, :, 2]).sum(1) + np.abs(x[:, 1:, 0] - x[:, :-1, 3]).sum(1)
    ) / 512
    excursion = np.abs(x).max((1, 2)) / np.where(s > 0, s, 1.0)
    return excursion


def main(folder):
    rev = verify()
    files = read(ROOT / "configs/tape.json")
    for f, v in files.items():
        assert sha(folder / f) == v["sha256"]
    bars = np.memmap(folder / "bars.i8", dtype="<i8", mode="r").reshape(-1, 5)
    runs = read(folder / "runs.json")
    rows = {}
    for k, n in [(1, 39681), (5, 6101), (15, 1498)]:
        samples = []
        for p, c, period, split, j, count in runs:
            if split != "train" or period != k or count < 512:
                continue
            v = (
                bars[j : j + (count // 512) * 512, 1:]
                .astype(np.float64)
                .reshape(-1, 512, 4)
            )
            assert np.all(v > 0)
            samples.append(summary(10000 * np.log(v / v[:, :1, :1])))
        scores = np.concatenate(samples)
        assert len(scores) == n
        rows[str(k)] = dict(
            n=n, quantiles=np.quantile(scores, [0.50, 0.95, 0.99, 1.0]).tolist()
        )
    emit("market.json", dict(release=rev, excursion=rows, files=files))
    print(rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
