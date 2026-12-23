"""Measure availability of price interactions and an independent first-hit question."""

from collections import Counter
import numpy as np
from .identity import CFG
from .market import SPLITS


def cross(a, b, c, d):
    return (
        np.sign(a - b)
        * np.sign(c - d)
        * np.maximum(
            0,
            np.minimum(np.maximum(a, b), np.maximum(c, d))
            - np.maximum(np.minimum(a, b), np.minimum(c, d)),
        )
    )


def interactions(x, span):
    # x is positive OHLC, in units of 1/10000 of a quote.
    y = x.reshape(-1, 4, span // 4, 4)
    top = y[:, :, :, 1].max(2)
    bottom = y[:, :, :, 2].min(2)
    return np.stack(
        [cross(*v.T) for v in (np.log(top) * 10000, -np.log(bottom) * 10000)], 1
    )


def effective(counts):
    w = np.asarray(list(counts.values()), dtype=float)
    return float(w.sum() ** 2 / (w @ w)) if w.size else 0.0


def first_hit(x):
    a = x[:, :256]
    h, low = a[:, :, 1], a[:, :, 2]
    hi, lo = h.argmax(1), low.argmin(1)
    unique = ((h == h.max(1, keepdims=True)).sum(1) == 1) & (
        (low == low.min(1, keepdims=True)).sum(1) == 1
    )
    cell = np.where(
        hi == lo, -1, 2 * (a[:, -1, 3] >= a[:, 0, 0]).astype(int) + (hi < lo)
    )
    return cell, unique


def account(bars, cat, k, s):
    rows = [
        (p, u)
        for p, c, period, split, j, n in cat["runs"]
        if period == k and split == s
        for u in range(j, j + n - 511, 512)
    ]
    cells = [Counter() for _ in range(4)]
    products = [set() for _ in range(4)]
    stats = {span: np.zeros((2, 4)) for span in CFG["spans"]}
    unique = same = adjacent = 0
    for i in range(0, len(rows), 256):
        pp, j = zip(*rows[i : i + 256])
        idx = np.array(j)[:, None] + np.arange(512)
        panel = bars[idx]
        x = np.rint(panel["value"][:, :, :4] * 1e4).astype(np.int64)
        assert (x > 0).all()
        cell, one = first_hit(x)
        unique += int((one & (cell >= 0)).sum())
        same += int((cell == -1).sum())
        adjacent += int((np.diff(x[:, :, 3], axis=1) == 0).sum())
        for g, p, t in zip(cell, pp, panel["time"][:, -1], strict=True):
            if g >= 0:
                cells[g][int(t) // (1440 * CFG["block_days"])] += 1
                products[g].add(p)
        if s == "train":
            for span in stats:
                z = interactions(x, span)
                stats[span] += np.stack(
                    [(z > 0).sum(0), (z < 0).sum(0), (z == 0).sum(0), (z**2).sum(0)], 1
                )
    summary = [
        dict(n=sum(c.values()), products=len(p), blocks=len(c), effective=effective(c))
        for c, p in zip(cells, products)
    ]
    assert sum(q["n"] for q in summary) + same == len(rows)
    data = dict(
        full=len(rows),
        first_256_cells=summary,
        same_bar=same,
        unique_both_different=unique,
        tied_close_pairs=adjacent,
        all_close_pairs=len(rows) * 511,
    )
    if s == "train":
        data["relations"] = {
            span: [
                dict(
                    positive=int(a),
                    negative=int(b),
                    zero=int(c),
                    rms=float(np.sqrt(ss / (a + b + c))),
                )
                for a, b, c, ss in values
            ]
            for span, values in stats.items()
        }
    return data


def coverage(bars, cat):
    result = {
        f"{s}_{k}": account(bars, cat, k, s) for s in SPLITS for k in CFG["periods"]
    }
    return result


def certified(result, k):
    return dict(
        calibration=all(
            c["n"] >= CFG["cal_per_cell"]
            for c in result[f"calibration_{k}"]["first_256_cells"]
        ),
        development=all(
            c["n"] >= CFG["dev_per_cell"]
            and c["effective"] >= CFG["min_dev_effective"]
            and c["products"] >= CFG["min_products"]
            for c in result[f"development_{k}"]["first_256_cells"]
        ),
        supervision=all(
            min(c["positive"], c["negative"]) >= 64 and c["rms"] > 0
            for rows in result[f"train_{k}"]["relations"].values()
            for c in rows
        ),
    )
