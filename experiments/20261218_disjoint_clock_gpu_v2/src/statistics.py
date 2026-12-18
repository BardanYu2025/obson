"""Matched 28-day calendar clusters. No step, timestamp or seed counts as a new market."""

import numpy as np

from .identity import CFG
from .questions import event, strata


def dates(p):
    return np.unique(
        np.concatenate(
            [p[key][:, 3] for key in ("single", "opposite", "turn", "pairs")]
        )
    )


def scalar(x, rows, days):
    x = np.asarray(x, dtype=float)
    mu = float(x.mean())
    g = np.bincount(
        np.searchsorted(days, rows[:, 3]),
        weights=(x - mu) / len(x),
        minlength=len(days),
    )
    return dict(score=mu, influence=g.tolist())


def balanced(y, ok, rows, days, names, anchor):
    # Each product and each non-zero direction within it have equal mass.
    if ok.shape != y.shape or len(rows) != len(ok):
        raise ValueError("alignment")
    detail = {}
    mu = []
    phi = np.zeros(len(days))
    at = np.searchsorted(days, rows[:, 3])
    for pr, i, masks, count, valid in strata(rows, y):
        scores = []
        for group, n in zip(masks, count, strict=True):
            if not n:
                scores.append(None)
                continue
            v = (ok[i] * group).sum(1)
            avg = float(v.sum() / n)
            scores.append(avg)
            if valid:
                mu.append(avg)
                phi += np.bincount(
                    at[i], weights=(v - avg * group.sum(1)) / n, minlength=len(days)
                )
        detail[str(names[pr])] = dict(n=count, score=scores, included=valid)
    if not mu:
        raise ValueError("No two-sided product")
    valid = y != 0

    def natural(x):
        denom = valid[:, x].sum()
        return float((ok[:, x] * valid[:, x]).sum() / denom) if denom else None

    return dict(
        score=float(np.mean(mu)),
        influence=(phi / len(mu)).tolist(),
        n=int(valid.sum()),
        other=int((~valid).sum()),
        natural=natural(slice(None)),
        legacy_natural=natural(anchor),
        by_position_count=valid.sum(0).tolist(),
        by_position_hits=(ok * valid).sum(0).tolist(),
        by_product=detail,
    )


def cells(y, a, b):
    # Return per-history sufficient statistics for the two-class double-hit F1.
    counts = []
    for s in (1, -1):
        actual = np.broadcast_to(y[:, None, :] == s, a.shape)
        called = (a == s) | (b == s)
        hit = actual & (a == s) & (b == s)
        counts.append(np.stack([v.sum((1, 2)) for v in (actual, called, hit)], axis=1))
    return np.stack(counts, axis=1)


def fscore(c, rows, days):
    total = c.sum(0)
    t, p, h = total.T
    den = (t + p).clip(min=1)
    score = 2 * h / den
    # Derivative of the ratio with respect to each whole-block multiplicity.
    drift = (2 * c[:, :, 2] - score * (c[:, :, 0] + c[:, :, 1])) / den
    g = np.bincount(
        np.searchsorted(days, rows[:, 3]), weights=drift.mean(1), minlength=len(days)
    )
    return dict(score=float(score.mean()), influence=g.tolist(), counts=total.tolist())


def repeated(uv, y, p, days):
    rows = p["turn"]
    a = event(uv)
    t = y[:, None, :]
    out = fscore(cells(y, a[:, :-1], a[:, 1:]), rows, days)
    out.update(
        single=fscore(cells(y, a, a), rows, days),
        boundary=fscore(cells(y, a[:, 31:32], a[:, 32:33]), rows, days),
        wrong=fscore(cells(y, a[p["swap"], :-1], a[p["swap"], 1:]), rows, days),
        flips=float((a[:, 1:] != a[:, :-1]).mean()),
        nonturn=int((y == 0).sum()),
        miss=int(((a != t) & (t != 0)).sum()),
        nonzero_incorrect=int(((a != 0) & (a != t)).sum()),
        position_correct=(a == t).mean((0, 1)).tolist(),
        phase_correct=(a == t).mean((0, 2)).tolist(),
        next_when_correct=float(
            ((a[:, 1:] == t) & (a[:, :-1] == t) & (t != 0)).sum()
            / max(1, ((a[:, :-1] == t) & (t != 0)).sum())
        ),
    )
    return out


def matched(uv, y, rows=None, days=None):
    if uv.shape != (len(y), 2, 5, 2):
        raise ValueError("five successive addresses per side")
    p = event(uv)
    ok = p == y[:, :, None]
    four = ok[:, :, 2:4].all((1, 2))
    margin = y[:, :, None] * (uv[..., 0] - uv[..., 1]) / 2
    out = dict(
        single=float(ok.mean()),
        four=int(four.sum()),
        score=float(four.mean()),
        pairs=len(y),
        both_each=ok[:, :, 2:4].all(2).mean(0).tolist(),
        all_ten=int(ok.all((1, 2)).sum()),
        switch=int(ok[:, :, :2].all((1, 2)).sum()),
        margin=float(margin.mean()),
        phase_hits=ok.sum((0, 1)).tolist(),
    )
    if rows is not None:
        # Exact within-pair orientation randomization. Same contract, date block, position and size.
        # The two labels are opposite. Hold predictions fixed, reverse the two histories half the time.
        reverse = (p[:, ::-1, 2:4] == y[:, :, None]).all((1, 2))
        null = (four.astype(float) + reverse) / 2
        out.update(scalar(four, rows, days), wrong=scalar(null, rows, days))
    return out


def intervals(gaps, days):
    # Paired cluster bootstrap of the centered influence functions, same weights across all tests.
    n = len(days)
    if n < 2:
        raise ValueError("too few calendar blocks")
    phi = np.asarray([q[1] for q in gaps.values()]).T
    if phi.shape[0] != n or not np.isfinite(phi).all() or abs(phi.sum(0)).max() > 1e-7:
        raise ValueError("uncentered influence")
    rng = np.random.default_rng(CFG["bootstrap_seed"])
    rep = rng.multinomial(n, np.full(n, 1 / n), size=CFG["resamples"])
    se = np.linalg.norm(phi, axis=0) * np.sqrt(n / (n - 1))
    simulation = (rep - 1) @ phi * np.sqrt(n / (n - 1))
    active = se > 1e-12
    critical = (
        float(
            np.quantile(
                abs(simulation[:, active] / se[active]).max(1), 1 - CFG["alpha"]
            )
        )
        if active.any()
        else 0.0
    )
    week = np.unique(days // 2, return_inverse=True)[1]
    batch = np.zeros((int(week.max()) + 1, phi.shape[1]))
    np.add.at(batch, week, phi)
    wide = np.linalg.norm(batch, axis=0) * np.sqrt(len(batch) / max(1, len(batch) - 1))
    out = {}
    for j, (key, (v, _)) in enumerate(gaps.items()):
        half = critical * se[j]
        out[key] = dict(
            gap=float(v),
            lo=float(v - half),
            hi=float(v + half),
            half_width=float(half),
            se56=float(wide[j]),
            informative=bool(active[j]),
        )
    return dict(days=days.tolist(), critical=critical, simultaneous=out)
