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
    diff = []
    plateau = single = double = 0
    for j in range(0, len(ids), 256):
        ix = np.array(ids[j : j + 256])[:, None] + np.arange(512)
        assert np.all(bars["m"][ix] < np.datetime64("2022-10-01", "m").astype(int))
        c = bars["x"][ix, 3]
        d = np.diff(c, axis=1)
        delta = np.abs(np.diff(np.log(c), axis=1) * 1e4)
        diff.append(delta.ravel())
        plateau += int((d == 0).sum())
        single += int(((d[:, 1:] == 0) ^ (d[:, :-1] == 0)).sum())
        double += int(((d[:, 1:] == 0) & (d[:, :-1] == 0)).sum())
    d = np.concatenate(diff)
    nz = d[d > 0]
    result = dict(
        commit=rev,
        windows=len(ids),
        edges=len(d),
        equal=plateau,
        one_equal=single,
        both_equal=double,
        fraction_equal=plateau / len(d),
        nonzero_bp_q001_q01_q1_q50=np.quantile(nz, [0.001, 0.01, 0.1, 0.5]).tolist(),
        cuts={
            str(t): float((nz <= t).mean()) for t in [0.01, 0.05, 0.10, 0.25, 0.5, 1.0]
        },
    )
    print(result)
    emit("market.json", result)


if __name__ == "__main__":
    main()
