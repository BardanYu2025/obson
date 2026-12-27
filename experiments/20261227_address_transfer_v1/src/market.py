"""Price arithmetic on the training split only. No neural operations."""

import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from .measure import quartet, context, merge, write
from .questions import choose


def raw(q):
    hl = q[..., 1:3]
    return dict(
        oracle=hl,
        wrong_address=np.roll(hl, 256, axis=1),
        close=np.repeat(q[..., 3:], 2, axis=2),
    )


def margins(q):
    ids, addr = choose(q)
    part = q[ids].reshape(-1, 64, 8, 4)[np.arange(len(ids))[:, None], addr, :, 1:3]
    diff = np.diff(np.sort(np.log(part) * [1, -1], axis=2)[:, :, -2:], axis=2) * 1e4
    return diff.min((1, 2, 3))


def screen(folder):
    doc = json.loads(
        (Path(__file__).resolve().parents[1] / "configs/tape.json").read_text()
    )
    for name, ref in doc["files"].items():
        with (folder / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != ref["sha256"]:
                raise ValueError(name)
    tape = np.memmap(folder / "bars.i8", mode="r", dtype="<i8").reshape(-1, 5)
    runs = json.loads((folder / "runs.json").read_text())
    result = {}
    for period, total in ((1, 39681), (5, 6101), (15, 1498)):
        starts = [
            i
            for _, _, k, split, j, n in runs
            if k == period and split == "train"
            for i in range(j, j + n - 511, 512)
        ]
        if len(starts) != total or (np.diff(starts) < 512).any():
            raise ValueError("invalid segmentation")
        stats = {}
        gaps = []
        for j in range(0, total, 256):
            rows = tape[np.array(starts[j : j + 256])[:, None] + np.arange(512)]
            if (rows[..., 0] >= np.datetime64("2022-10-01", "m").astype(int)).any():
                raise ValueError("partition")
            q = rows[..., 1:]
            if (q <= 0).any():
                raise ValueError("bad quote")
            merge(
                stats,
                dict(
                    windows=len(q), quartet=quartet(q, raw), context=context(q, raw(q))
                ),
            )
            gaps.append(margins(q))
        g = np.concatenate(gaps)
        stats["min_gap_bp"] = dict(
            n=len(g),
            quantiles=np.quantile(g, [0.1, 0.5, 0.9]).tolist(),
            within_one=int((g <= 1.0).sum()),
        )
        result[str(period)] = stats
    return result


if __name__ == "__main__":
    write(sys.argv[2], screen(Path(sys.argv[1])))
