"""Absolute quote errors. Missing addresses never receive credit."""

import numpy as np


def fraction(num, den):
    return float(num / den) if den else None


def turn_table(truth, pred, present, tick):
    # Both series are oldest first. Compare ordered pairs of actual closing moves.
    u = np.diff(truth, axis=1)
    v = np.diff(pred, axis=1)
    ok = present[:, 2:] & present[:, 1:-1] & present[:, :-2]
    real = u[:, 1:] * u[:, :-1] < 0
    swing = v[:, 1:] * v[:, :-1] < 0
    same_kind = u[:, 1:] * v[:, 1:] > 0
    gap = np.minimum(abs(u[:, 1:]), abs(u[:, :-1]))
    bp = abs(1e4 * np.diff(np.log(truth), axis=1))
    small = np.minimum(bp[:, 1:], bp[:, :-1])
    one = (tick[:, None] > 0) & (gap > 0) & (gap <= tick[:, None] * 1.000001)

    def row(m):
        pos = m & real
        neg = m & ~real
        hit = (pos & ok & swing & same_kind).sum()
        inverted = (pos & ok & swing & ~same_kind).sum()
        fp = (neg & ok & swing).sum()
        missing = (neg & ~ok).sum()
        return dict(
            true=int(pos.sum()),
            other=int(neg.sum()),
            hit=int(hit),
            inverted=int(inverted),
            false_count=int(fp),
            missing=int((m & ~ok).sum()),
            recall=fraction(hit, pos.sum()),
            false=fraction(fp, neg.sum()),
            false_or_missing=fraction(fp + missing, neg.sum()),
            precision=fraction(hit, hit + fp + inverted),
        )

    all0 = np.ones_like(real)
    return dict(
        all=row(all0),
        flat=row(gap == 0),
        zero_to_005=row((gap > 0) & (small <= 0.05)),
        bp005_to_015=row((small > 0.05) & (small <= 0.15)),
        bp015_to_05=row((small > 0.15) & (small <= 0.5)),
        tiny=row((gap > 0) & (small <= 0.5)),
        above_half=row(small > 0.5),
        sub_tick=row(one & (gap < tick[:, None] * 0.999999)),
        one_tick=row(one & (gap >= tick[:, None] * 0.999999)),
        large_tick=row((tick[:, None] > 0) & (gap > tick[:, None] * 1.000001)),
    )


def shadow(p):
    o, h, low, c = np.moveaxis(p, -1, 0)
    return np.stack((h - np.maximum(o, c), np.minimum(o, c) - low), -1)


def measure(q, p, length, tick, detail=False):
    # Contract grid is metadata for scoring only. No output rounding on the main task.
    b, n = q.shape[:2]
    valid = np.isfinite(p).all(-1)
    if q.shape != p.shape or not (
        np.array_equal(valid, np.arange(n)[None, :] >= n - length[:, None])
        and (q > 0).all()
        and (p[valid] > 0).all()
    ):
        raise ValueError("coverage mismatch")
    exact = length == n
    accepted = valid & exact[:, None]
    err = 1e4 * np.abs(np.log(p / q))
    worst = err.max(-1)
    ok = (worst < 0.5) & accepted
    marked = tick > 0
    grid = (abs(p - q).max(-1) < 0.5 * tick[:, None]) & accepted
    far = n // 2
    per = np.column_stack(
        (exact, ok.mean(1), ok[:, :far].mean(1), grid.mean(1), valid.mean(1))
    ).astype("f8")

    def summary(use):
        selected = err[valid & use]
        return dict(
            total=int(use.sum()),
            present=int((valid & use).sum()),
            joint=fraction((ok & use).sum(), use.sum()),
            mae_bp=selected.mean(0).tolist() if len(selected) else None,
            p95_bp=float(np.quantile(selected, 0.95)) if len(selected) else None,
        )

    stats = dict(
        length=float(exact.mean()),
        short=int((length < n).sum()),
        long=int((length > n).sum()),
        joint=float(per[:, 1].mean()),
        far=float(per[:, 2].mean()),
        coverage=float(valid.mean()),
        available=fraction(((worst < 0.5) & valid).sum(), valid.size),
        tick_windows=int(marked.sum()),
        half_tick=fraction(grid[marked].sum(), n * marked.sum()),
        turns=turn_table(q[:, :, 3], p[:, :, 3], accepted, tick),
        turns_visible=turn_table(q[:, :, 3], p[:, :, 3], valid, tick),
    )
    stats["visible_errors"] = summary(np.ones_like(valid))
    return stats, per, ok
