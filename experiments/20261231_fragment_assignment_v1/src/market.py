"""Price-only conditional codelengths on the locked training panel."""

import sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from frames import parent_runs, forbidden, CUT
from base import ROOT, read, sha, digest, save, ensure

SPAN = 28 * 1440


def collect(tape, pack):
    x, by, held = parent_runs(tape)
    exc = forbidden(pack)
    panels = defaultdict(list)
    for (product, c), runs in by.items():
        for first, last in runs[1]:
            for i in range(first, last - 511, 512):
                a, b = x[i, 0], x[i + 511, 0]
                if a < CUT or any(a < y and b >= s for s, y in exc[c]):
                    continue
                u = x[i : i + 512]
                ensure(np.all(np.diff(u[:, 0]) > 0) and np.all(u[:, 1:] > 0), "prices")
                panels["other" if product in held else "later"].append(
                    (product, c, i, u)
                )
    ensure(
        {k: len(v) for k, v in panels.items()} == {"other": 2159, "later": 9901},
        "support",
    )
    return panels


def support(q, block):
    # Compare every four-bar strip with the one half a chart away.
    a = q.reshape(len(q), 128, 4, 4)
    o, h, l, c = a.transpose(3, 0, 1, 2)
    level = o[:, :, 0]
    wick = (h - np.maximum(c, o)).max(2)
    direction = np.sign(c - o)
    changes = (direction[:, :, 1:] * direction[:, :, :-1] < 0).sum(2)
    peak = (
        np.minimum(c[:, :, 1:-1] - c[:, :, :-2], c[:, :, 1:-1] - c[:, :, 2:])
        .max(2)
        .clip(min=0)
    )
    keys = level[:, :64] - level[:, 64:]
    result = {}
    for name, value in [("chop", changes), ("turn", peak), ("wick", wick)]:
        gap = value[:, :64] - value[:, 64:]
        flags = np.stack(
            [(keys * x > 0) & (gap * y > 0) for x in (-1, 1) for y in (-1, 1)], 2
        )
        ok = flags.any(1).all(1)
        cnt = np.unique(block[ok], return_counts=True)[1].astype(float)
        result[name] = dict(
            usable=int(ok.sum()),
            fraction=float(ok.mean()),
            effective=float(cnt.sum() ** 2 / max(1, cnt @ cnt)),
            pairs=flags.sum((0, 1)).tolist(),
        )
    return result


def main(tape, pack, target):
    for f, h in read(ROOT / "release.json")["files"].items():
        ensure(sha(ROOT / f) == h, f)
    result = {}
    for name, rows in sorted(collect(tape, pack).items()):
        q = np.stack([r[:, 1:] for p, c, i, r in rows])
        block = np.array([r[-1, 0] // SPAN for p, c, i, r in rows])
        result[name] = dict(
            n=len(rows),
            products=len({p for p, c, i, r in rows}),
            addresses=digest([[p, c, i] for p, c, i, r in rows]),
            cases=support(q, block),
        )
    save(target, dict(release=sha(ROOT / "release.json"), panels=result))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
