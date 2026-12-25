"""Absolute quote errors. Missing addresses never receive credit."""

import numpy as np

from .identity import CFG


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
    if detail:
        a = np.broadcast_to(np.arange(n - 1, -1, -1), (b, n))
        groups = [(0, 0), (1, 7), (8, 15), (16, 63), (64, 127), (128, 255), (256, 511)]
        stats["distance"] = {
            f"{i}-{j}": summary((a >= i) & (a <= j)) for i, j in groups if i < n
        }
        stats["first"] = summary(a == n - 1)
        stats["old64"] = summary(a >= n - min(64, n))
        stats["old16"] = summary(a >= n - min(16, n))
        stats["near64"] = summary(a < min(64, n))
        stats["age_success_newest_first"] = ok.mean(0)[::-1].tolist()
        stats["all"] = summary(a >= 0)
        stats["gains"] = {
            "rising": summary(q[:, :, 3] > q[:, :, 0]),
            "falling": summary(q[:, :, 3] < q[:, :, 0]),
            "doji": summary(q[:, :, 3] == q[:, :, 0]),
        }
        w = shadow(q)
        stats["wick"] = {}
        for name, j in (("upper", 0), ("lower", 1)):
            stats["wick"][name] = dict(
                zero=summary(w[:, :, j] == 0), nonzero=summary(w[:, :, j] > 0)
            )
        # Absolute original quotes, exact ties count as no turn. Rounding is diagnostic only.
        if marked.any():
            a = tick[marked, None]
            stats["turns_rounded"] = turn_table(
                q[marked, :, 3],
                np.rint(p[marked, :, 3] / a) * a,
                accepted[marked],
                tick[marked],
            )
    return stats, per, ok


def stratify(rows, per):
    groups = {}
    for name, j in (("product", 0), ("block", 3)):
        labels = np.array([a[j] for a in rows])
        groups[name] = {
            str(k): dict(
                n=int((labels == k).sum()),
                length_joint_far=per[labels == k, :3].mean(0).tolist(),
            )
            for k in np.unique(labels)
        }
    return groups


def paired(rows, scores):
    # Simultaneous descriptive comparison to the strongest non-oracle control per bootstrap draw.
    key = np.array([a[3] for a in rows])
    k = np.unique(key)
    classes = ["model", "zero_step", "norm", "swap", "flat"]
    mat = np.array(
        [[scores[name][key == v, 1:3].mean(0) for name in classes] for v in k]
    )
    r = np.random.default_rng(CFG["bootstrap_seed"]).integers(
        len(k), size=(CFG["draws"], len(k))
    )

    def gain(x):
        return x[..., 0, :] - x[..., 1:, :].max(-2)

    value = gain(mat.mean(0))
    draws = gain(mat[r].mean(1))
    return dict(
        controls=classes[1:],
        blocks=len(k),
        joint_far_gain=value.tolist(),
        q025_q975=np.quantile(draws, [0.025, 0.975], axis=0).tolist(),
    )


def eligible(s):
    return s["effective"] >= CFG["blocks_min"] and s["products"] >= CFG["products_min"]


def decide(report, support):
    out = {}
    for axis, z in report["scores"].items():
        m = z["model"]
        lower = z["paired"]["q025_q975"][0]
        turn = m["turns"]["all"]
        flat = m["turns"]["flat"]
        one = m["turns"]["one_tick"]
        enough = (
            eligible(support["full"])
            and min(turn["true"], turn["other"], flat["other"], one["true"]) >= 128
        )
        gates = dict(
            length=m["length"] >= 0.9,
            joint=m["joint"] >= 0.5,
            far=m["far"] >= 0.4,
            gain=min(lower) > 0.02,
            recall=(turn["recall"] or 0) >= 0.8,
            false=turn["false_or_missing"] is not None
            and turn["false_or_missing"] <= 0.15,
            one_tick_recall=(one["recall"] or 0) >= 0.8,
            flat=flat["false_or_missing"] is not None
            and flat["false_or_missing"] <= 0.15,
        )
        out[axis] = dict(
            gates=gates, adequate=enough, passes=enough and all(gates.values())
        )
    w = report["interventions"]
    core = [c for c in w.values() if c["required"]]
    wick_support = (
        eligible(support["tick"])
        and bool(core)
        and all(c["min_count"] >= 12 for c in core)
    )
    wick = wick_support and all(c["worst_rate"] >= 0.5 for c in core)
    return dict(
        by_view=out,
        wick_support=wick_support,
        wick=wick,
        all_views_and_wick=wick and all(c["passes"] for c in out.values()),
        promotion=False,
    )
