"""Arithmetic only, no neural module or fitting."""

from pathlib import Path
import os
import numpy as np
from .identity import CFG, ROOT, sha, read


def count_support(mask, products, quarters):
    selected = quarters[mask]
    u, c = np.unique(selected, return_counts=True)
    e = float(c.sum() ** 2 / (c @ c)) if c.size else 0.0
    p = int(np.unique(products[mask]).size)
    return dict(
        windows=int(selected.size),
        products=p,
        quarters=len(u),
        effective=e,
        by_quarter={str(int(x)): int(y) for x, y in zip(u, c)},
        sufficient=bool(
            selected.size >= CFG["examples_min"]
            and p >= CFG["products_min"]
            and e >= CFG["kish_min"]
        ),
    )


def merge(x):
    # Store the true maximum and the new maximum when its own wick is taken off.
    # With ties, another bar still attains the same maximum.
    a, b, j = x
    left, right = a[:, ::2], a[:, 1::2]
    keep = left >= right
    return (
        np.maximum(left, right),
        np.where(keep, np.maximum(b[:, ::2], right), np.maximum(b[:, 1::2], left)),
        np.where(keep, j[:, ::2], j[:, 1::2]),
    )


def thresholds(x):
    # Adjacent consecutive equal-sized blocks; positive coordinate points outward.
    top, base, location = x
    assert (base <= top).all()
    a, b = top[:, :-1], top[:, 1:]
    u, v = base[:, :-1], base[:, 1:]
    high = np.minimum(a, b)
    low = np.maximum(u, v)
    impact = np.maximum(a - b, 0) - np.maximum(u - b, 0)
    mixed = np.maximum(high - low, 0)
    ab = (
        np.maximum(a - b, 0)
        - np.maximum(u - b, 0)
        - np.maximum(a - v, 0)
        + np.maximum(u - v, 0)
    )
    assert np.array_equal(ab, -mixed)
    assert np.array_equal(impact > 0, (a > b) & (a > u))
    return a, b, impact, mixed, location[:, 1:] - location[:, :-1]


def extrema(raw, side):
    # Inputs are registered fixed-point quotes in each native product. Low side uses the opposite sign.
    if side == "high":
        top, body = raw[:, :, 1], np.maximum(raw[:, :, 0], raw[:, :, 3])
    else:
        assert side == "low"
        top, body = -raw[:, :, 2], -np.minimum(raw[:, :, 0], raw[:, :, 3])
    return (
        top,
        body,
        np.broadcast_to(np.arange(raw.shape[1], dtype=np.int16), top.shape),
    )


def audit_side(raw, side):
    x = extrema(raw, side)
    out = {}
    k = 1
    full = None
    while x[0].shape[1] > 1:
        a, b, impact, mixed, gap = thresholds(x)
        assert (gap >= 1).all()
        e = a > b
        # Per-level arithmetic on genuine, unedited quotes only.
        out[str(2 * k)] = np.column_stack(
            [
                np.full(len(raw), a.shape[1]),
                e.sum(1),
                (a < b).sum(1),
                (a == b).sum(1),
                (impact > 0).sum(1),
                (mixed > 0).sum(1),
            ]
        )
        if a.shape[1] == 1:
            far = gap[:, 0] >= CFG["old_gap"]
            full = dict(
                older_wick_changes=(impact[:, 0] > 0),
                both_wicks_interact=(mixed[:, 0] > 0),
                both_wicks_far=(mixed[:, 0] > 0) & far,
            )
        x = merge(x)
        k *= 2
    return out, full


def starts(catalog, step):
    n = CFG["cap"]
    seq = [
        (p, j)
        for p, contract, t, part, start, size in catalog["runs"]
        if part == "train" and t == step
        for j in range(start, start + size - n + 1, n)
    ]
    assert len(seq) > 0 and np.all(np.diff([j for p, j in seq]) >= n)
    return seq


def period(bars, seq):
    n = CFG["cap"]
    products = np.array([p for p, j in seq])
    names = ["high", "low"]
    counts = {s: {} for s in names}
    full = {s: {} for s in names}
    quarters = []
    for start in range(0, len(seq), 192):
        part = seq[start : start + 192]
        ii = np.array([j for p, j in part])[:, None] + np.arange(n)
        t = bars["m"][ii]
        assert (np.diff(t, axis=1) > 0).all() and t.max() < np.datetime64(
            "2022-10-01", "m"
        ).astype(int)
        quarters.append(
            t[:, -1].astype("datetime64[m]").astype("datetime64[M]").astype(int) // 3
        )
        r = bars["x"][ii, :4]
        assert np.isfinite(r).all() and (r > 0).all()
        v = np.rint(r * 1.0e4).astype(np.int64)
        assert np.abs(v - r * 1.0e4).max() < 1.0e-5 and (v > 0).all()
        assert (v[:, :, 1] >= np.maximum(v[:, :, 0], v[:, :, 3])).all()
        assert (v[:, :, 2] <= np.minimum(v[:, :, 0], v[:, :, 3])).all()
        for name in names:
            a, b = audit_side(v, name)
            for key, h in a.items():
                counts[name].setdefault(key, np.zeros(6, dtype="i8"))
                counts[name][key] += h.sum(0)
            for key, value in b.items():
                full[name].setdefault(key, []).append(value)
    qq = np.concatenate(quarters)
    assert qq.shape == products.shape
    labels = [
        "pairs",
        "old_win",
        "recent_win",
        "tie",
        "older_wick_changes",
        "both_wicks_interact",
    ]
    by_scale = {
        s: {k: dict(zip(labels, row.tolist())) for k, row in counts[s].items()}
        for s in names
    }
    for rows in by_scale.values():
        for k, row in rows.items():
            assert row["pairs"] == len(seq) * (2 * n // int(k) - 1)
            assert row["pairs"] == row["old_win"] + row["recent_win"] + row["tie"]
    support = {
        s: {
            k: count_support(np.concatenate(v), products, qq)
            for k, v in full[s].items()
        }
        for s in names
    }
    return dict(
        windows=len(seq),
        products=len(np.unique(products)),
        scales=by_scale,
        full=support,
    )


def inspect():
    here = Path(os.environ["BABEL_CACHE"])
    src = read(ROOT / "configs/binding.json")
    for name, h in src["cache"].items():
        if sha(here / name) != h:
            raise ValueError(name)
    c = read(here / "catalog.json")
    assert (c["inputs"], c["design"]) == (src["inputs_hash"], src["design_hash"])
    bars = np.memmap(here / "bars.bin", mode="r", dtype=[("m", "<i4"), ("x", "<f8", 7)])
    out = {}
    for step, num in zip(CFG["periods"], CFG["parents"], strict=True):
        a = starts(c, step)
        assert len(a) == num
        out[str(step)] = period(bars, a)
    return out
