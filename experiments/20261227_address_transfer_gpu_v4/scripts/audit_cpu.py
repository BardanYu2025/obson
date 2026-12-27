"""Artificial probes plus deterministic price arithmetic. Never load neural networks."""

import json
import sys
from pathlib import Path
import numpy as np

from src import blind, standalone as legacy
from src.identity import check, offline_ticks, ROOT, read, release
from src.tape import Panel


def noise(seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(765, 4093))
    test = rng.normal(size=(7046, 4093))
    y = np.repeat([-1, 1, -1, 1], [333, 50, 34, 348])
    ty = np.repeat([-1, 1, -1, 1], [3061, 412, 437, 3136])
    g = legacy.cells(np.repeat([-1, 1], [383, 382]), y)
    weights = (g / g.sum(0)).sum(1)
    base, cap, df = blind.solutions(x, y[:, None], weights)
    results = {}
    for key, w in (("base", base), ("bounded", cap)):
        pred = blind.probe(x, w)[:, 0]
        dev = blind.probe(test, w)[:, 0]
        out = [
            float((np.sign(dev[i]) == ty[i]).mean())
            for i in np.split(np.arange(len(ty)), [3061, 3473, 3910])
        ]
        results[key] = dict(
            train=float((np.sign(pred) == y).mean()), independent=float(np.mean(out))
        )
    return dict(seed=seed, capacity=df, scores=results)


def audit(folder):
    for name, ref in read(ROOT / "configs/tape.json")["files"].items():
        check(folder / name, ref)
    panel = Panel(folder, offline_ticks())

    def facts(rows):
        q = panel.arrays(rows)[0]
        return (
            legacy.quotes(q)["summary"],
            legacy.order(q[:, :, 1:3]),
            np.array([r[0] for r in rows]),
        )

    a, u, p = facts(panel.fit_rows)
    b, v, s = facts(panel.rows["development"])
    ids, d = legacy.pool(a, b, p, s)
    y = u[ids]
    matched = (y > 0).any(1) & (y < 0).any(1)
    groups = legacy.cells(b[:, 0], v)
    keep = groups & matched[:, None]
    ca = legacy.cells(a[:, 0], u).sum(0)

    def rate(sim):
        scores = legacy.auc(sim, v, y)
        return float(np.mean([scores[g].mean() for g in keep.T]))

    def fraction(x):
        return x[:, 0] / np.where(x[:, 1] > 0, x[:, 1], 1)

    gap = np.abs(fraction(b)[:, None] - fraction(a)[ids])
    history = np.minimum((y > 0).sum(1), (y < 0).sum(1))
    return dict(
        eligible=groups.sum(0).tolist(),
        selected=keep.sum(0).tolist(),
        calibration_cells=ca.tolist(),
        weighted_n=float(16 / np.sum(1 / ca)),
        candidate_distance=rate(-d),
        net_over_range=rate(-gap),
        one_minority=int((keep.any(1) & (history == 1)).sum()),
        with_order=int((u != 0).sum()),
        folds=[
            [k, int(train.sum()), int(val.sum()), int((~(train | val)).sum())]
            for k, train, val in blind.folds(panel.fit_clock)
        ],
    )


if __name__ == "__main__":
    print(
        json.dumps(
            dict(
                release=release(),
                artificial=[noise(i) for i in [11, 12]],
                price_arithmetic=audit(Path(sys.argv[1])),
            ),
            allow_nan=False,
        )
    )
