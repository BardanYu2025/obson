"""Readers with no market metadata or neural parameters. Score before selecting."""

import numpy as np

from .standalone import REG, SEED, cells, cross, levels, unit

ALL = ("content", "initial", "raw", "close", "summary", "unordered", "endpoints")


def unordered(q):
    # End bars fixed. Sort the interior separately by field, erase temporal order.
    # Avoid the time-dependent gap term in the ordinary relative-price scale.
    r = np.log(q / q[:, :1, :1])
    width = r[:, :, 1].max(1) - r[:, :, 2].min(1)
    r /= np.where(width > 0, width, 1.0)[:, None, None]
    r[:, 1:-1] = np.sort(r[:, 1:-1], axis=1)
    change = r[:, -1, 3]
    return dict(
        unordered=r.reshape(len(q), -1),
        endpoints=np.stack(
            [
                change,
                abs(change),
                change * abs(change),
                r[:, :, 1].max(1),
                r[:, :, 2].min(1),
            ],
            1,
        ),
    )


def all_cosine(z, normalized_gallery):
    """No shortlist, product, raw price, query label or fitted linear head."""
    if (
        z.ndim != 2
        or normalized_gallery.ndim != 2
        or z.shape[1] != normalized_gallery.shape[1]
    ):
        raise ValueError("bad retrieval shape")
    scores = unit(z) @ normalized_gallery.T
    if not np.isfinite(scores).all():
        raise ArithmeticError("nonfinite cosine")
    return scores


def rank_probability(scores, labels, eligible=None):
    """P(positive example outranks negative) before querying which sign is correct."""
    if (
        scores.ndim != 2
        or labels.shape != (scores.shape[1],)
        or not np.isin(labels, [-1, 0, 1]).all()
    ):
        raise ValueError("bad gallery labels")
    if eligible is not None and (
        eligible.dtype != bool or eligible.shape != scores.shape
    ):
        raise ValueError("invalid post-stratum")
    out = []
    for i, row in enumerate(scores):
        target = labels if eligible is None else labels * eligible[i]
        pos = row[target > 0]
        neg = np.sort(row[target < 0])
        if not len(pos) or not len(neg):
            # Do not impute a score for a missing class.
            out.append(-1.0)
            continue
        hits = np.searchsorted(neg, pos, "left") + np.searchsorted(neg, pos, "right")
        out.append(float(hits.sum() / (2 * len(pos) * len(neg))))
    return np.array(out)


def folds(clock):
    """Exclude validation time spans across ALL contracts, including straddlers."""
    if clock.ndim != 2 or clock.shape[1] != 3 or not (clock[:, 0] <= clock[:, 1]).all():
        raise ValueError("bad time bounds")
    lo, hi, group = clock.T
    for k in np.unique(group):
        val = group == k
        left = lo[val].min()
        right = hi[val].max()
        train = (hi < left) | (lo > right)
        assert not (train & val).any()
        yield int(k), train, val


def solutions(x, y, weights):
    """Original ridge and bounded slope degrees of freedom. Neither uses test data."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if y.ndim != 2 or len(y) != len(x) or not (weights > 0).all():
        raise ValueError("bad training pairs")
    p = weights / weights.sum()
    mx = p @ x
    my = p @ y
    a = np.sqrt(p[:, None]) * (x - mx)
    b = np.sqrt(p[:, None]) * (y - my)
    gram = a @ a.T
    base = REG * np.trace(gram) / len(x)
    if not base > 0:
        raise ValueError("constant features")
    spectrum = np.maximum(np.linalg.eigvalsh(gram), 0.0)
    effective = float(1 / (p @ p))
    limit = np.sqrt(effective)

    def df(lam):
        return float(np.sum(spectrum / (spectrum + lam)))

    # tr(K)/limit is an analytic feasible upper bound for lambda.
    lo, hi = base, max(base, spectrum.sum() / limit)
    if df(base) <= limit:
        hi = base
    else:
        for _ in range(48):
            mid = (lo + hi) / 2
            if df(mid) > limit:
                lo = mid
            else:
                hi = mid
    if df(hi) > limit + 1e-7:
        raise ArithmeticError("df budget")

    def solve(lam):
        system = gram.copy()
        system.flat[:: len(x) + 1] += lam
        dual = np.linalg.solve(system, b)
        if not np.linalg.norm(system @ dual - b) <= 1e-8 * max(
            np.linalg.norm(b), 1e-12
        ):
            raise ArithmeticError("bad ridge solve")
        coef = a.T @ dual
        return np.vstack((coef, my - mx @ coef))

    return (
        solve(base),
        solve(hi),
        dict(
            effective=effective,
            original_df=df(base),
            bounded_df=df(hi),
            bound=float(limit),
            lambda_base=float(base),
            lambda_bounded=float(hi),
        ),
    )


def probe(x, w):
    return np.asarray(x, dtype=np.float64) @ w[:-1] + w[-1]


def train(x, y, g, levels_y, subset):
    idx = subset & g.any(1)
    counts = g[idx].sum(0)
    if not (counts > 0).all():
        raise ValueError("missing calibration class in fold")
    weights = (g[idx] / counts).sum(1)
    first = x[idx]
    targets = y[idx, None]
    base, cap, diag = solutions(first, targets, weights)
    perm = np.random.default_rng(SEED).permutation(len(first))
    _, null, _ = solutions(first[perm], targets, weights)
    old_levels, new_levels, aux = solutions(
        x[subset], levels_y[subset], np.ones(subset.sum())
    )
    return np.column_stack([base, cap, null, old_levels, new_levels]), dict(
        order=diag, intervals=aux, counts=counts.tolist()
    )


def balanced(y, g, s):
    correct = np.sign(s[:, :3]) == y[:, None]
    return np.mean([correct[m].mean(0) for m in g.T], axis=0).tolist()


def interval_read(scores):
    return np.stack([cross(scores[:, 3:11]), cross(scores[:, 11:19])], 1)


def interval_rate(truth, scores):
    pred = interval_read(scores)
    out = {}
    for j, k in enumerate(("high", "low")):
        t = truth[:, :, :, j]
        m = (t != 0).all((1, 2)) & (np.abs(t.sum((1, 2))) == 2)
        ok = (pred[:, :, :, :, j] == t[:, None]).all((2, 3))
        out[k] = dict(n=int(m.sum()), rates=ok[m].mean(0).tolist() if m.any() else [])
    return out


def fit(x, y, drift, raw, clock):
    g = cells(drift, y)
    target = levels(raw)
    oof = np.zeros((len(x), 19))
    touched = np.zeros(len(x), int)
    desc = []
    for k, sub, val in folds(clock):
        w, info = train(x, y, g, target, sub)
        oof[val] = probe(x[val], w)
        touched[val] += 1
        desc.append(
            dict(
                block=k,
                train=int(sub.sum()),
                omitted=int((~(sub | val)).sum()),
                validation=int(val.sum()),
                train_cells=info["counts"],
            )
        )
    if not (touched == 1).all() or not np.isfinite(oof).all():
        raise ArithmeticError("fold coverage")
    w, report = train(x, y, g, target, np.ones(len(x), bool))
    insample = probe(x, w)
    ref = cross(target)
    report.update(
        folds=desc,
        in_sample=balanced(y, g, insample),
        out_of_fold=balanced(y, g, oof),
        interval_in_sample=interval_rate(ref, insample),
        interval_out_of_fold=interval_rate(ref, oof),
    )
    return w, report, oof
