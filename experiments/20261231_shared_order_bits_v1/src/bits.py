"""Closed-form predictive codelengths, no learned parameters or state files."""

import math
import numpy as np
from base import ensure


# At most three 128-bar slices, with no transition spanning a slice boundary.
def tables():
    idx = np.arange(385)
    lg = np.vectorize(math.lgamma)
    return (
        (lg(idx + 0.5) - math.lgamma(0.5)) / math.log(2),
        lg(idx + 1.0) / math.log(2),
    )


HALF, ONE = tables()


def logp(counts):
    # Log2 probability for the actual ordered string, not the count histogram.
    a, b = counts[..., 0], counts[..., 1]
    return (HALF[a] + HALF[b] - ONE[a + b]).sum(-1)


def hist(x):
    # Condition on missing marks (0) and first sign in each uninterrupted run.
    # Never reconnect the two sides of a missing mark.
    a, b = x[:, :, :-1], x[:, :, 1:]
    return np.stack(
        [((a == i) & (b == j)).sum(2) for i in (-1, 1) for j in (-1, 1)], 2
    ).reshape(*x.shape[:2], 2, 2)


def shuffled(x, rng):
    y = x.copy()
    s = x != 0
    left = np.argsort(np.where(s, rng.random(x.shape), 2.0), axis=-1)
    y[s] = np.take_along_axis(x, left, axis=2)[
        np.arange(x.shape[2]) < s.sum(2, keepdims=True)
    ]
    ensure(
        np.array_equal(y == 0, ~s) and np.array_equal(y.sum(2), x.sum(2)), "marginals"
    )
    return y


def compare(h, with_near, other, source=0):
    # For each query target use its own immediate history in both arms, or
    # no local evidence in either. The remote history is the only swap.
    u = h[:, source]
    v = h[:, 3]
    n = h[:, 2] if with_near else 0
    baseline = logp(n + v) - logp(n + np.zeros_like(v))

    def increment(hx):
        return logp(n + hx + v) - logp(n + hx) - baseline

    same, cross = increment(u), increment(u[other])
    return np.stack([same - cross, same], axis=-1)


def measures(x, other):
    h = hist(x)
    m = h.sum(-2, keepdims=True)
    ret = {}
    for label, local, src in [
        ("far", False, 0),
        ("added", True, 0),
        ("near", False, 2),
    ]:
        prior = compare(m, local, other, src)
        chain = compare(h, local, other, src)
        ret[label + "_marginal"] = prior[:, 0]
        ret[label + "_ordered"] = chain[:, 0]
        ret[label + "_excess"] = (chain - prior)[:, 0]
        ret[label + "_vs_omit"] = chain[:, 1]
    return ret


def streams(q, d):
    # Each group consists of a whole number of observed bars. No next open.
    x = q.reshape(len(q), 4, 128 // d, d, 4).astype(np.float64)
    body = x[:, :, :, -1, 3] - x[:, :, :, 0, 0]
    signs = np.sign(body).astype("i1")
    active = np.where(signs == 0, -1, 1)
    span = x[:, :, :, :, 1].max(-1) - x[:, :, :, :, 2].min(-1)
    return signs, active, span


def summary(score, blocks):
    names = list(score)
    v = np.stack(list(score.values()), 1)
    labels, ix, cnt = np.unique(blocks, return_inverse=True, return_counts=True)
    ensure(len(labels) > 1 and np.isfinite(v).all(), "support")
    sums = np.zeros((len(cnt), len(names)))
    np.add.at(sums, ix, v)
    draws = np.random.default_rng(14121).multinomial(
        len(cnt), np.full(len(cnt), 1 / len(cnt)), 4000
    )
    boot = draws @ sums / (draws @ cnt)[:, None]
    lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
    return dict(
        n=len(v),
        blocks=len(cnt),
        effective=float(len(v) ** 2 / (cnt @ cnt)),
        rates={k: [float(y) for y in q] for k, q in zip(names, zip(v.mean(0), lo, hi))},
        block_ids=labels.tolist(),
        sizes=cnt.tolist(),
        order=names,
        sums=sums.tolist(),
    )


def screen(q, indices, d):
    other = np.arange(len(q)) ^ 1
    sign, activity, span = streams(q, d)
    # One common, time-symmetric threshold for both windows in each pair.
    # The first quarters alone determine this diagnostic threshold.
    med = np.median(span[:, 0].reshape(len(q) // 2, -1), axis=1).repeat(2)[
        :, None, None
    ]
    mag = np.where(span > med, 1, -1)
    out = measures(sign, other)
    for prefix, data in [("nonzero", activity), ("width", mag)]:
        for k, v in measures(data, other).items():
            out[prefix + "_" + k] = v
    # Pair structure, timing of zeros and frequencies are held fixed under this null.
    rng = np.random.default_rng(38000 + d)
    mix = {k: np.zeros(len(q)) for k in ["far_excess", "added_excess", "near_excess"]}
    for _ in range(32):
        draw = measures(shuffled(sign, rng), other)
        for k in mix:
            mix[k] += draw[k] / 32.0
    for k, values in mix.items():
        out[k + "_shuffle"] = values
        out[k + "_net"] = out[k] - values
    z = summary(out, indices)
    z["pairs_in_target"] = int(hist(sign)[:, 3].sum())
    z["median_target_pairs"] = float(np.median(hist(sign)[:, 3].sum((1, 2))))
    z["zero_target_pairs"] = int((hist(sign)[:, 3].sum((1, 2)) == 0).sum())
    return z


def toy():
    # Uniform worlds of independent fair bits. Same entropy operator on a
    # shared latent bit, a copy, irrelevant randomness and a common nuisance.
    from itertools import product

    u = np.array(list(product([0, 1], repeat=6)))
    common, *rest = u.T

    def H(*x):
        if not x:
            return 0.0
        cnt = np.unique(np.column_stack(x), axis=0, return_counts=True)[1]
        p = cnt / len(u)
        return float(-p @ np.log2(p))

    def net(x, y, v=()):
        single = [H(*v, i) + H(*v, y) - H(*v, i, y) - H(*v) for i in x]
        cost = H(*v, y) - H(*v)
        return dict(credits=single, charge=cost, net=sum(single) - cost)

    mixed = [np.column_stack([common, j]) for j in rest[:4]]
    # A masked example can hide the useful signal in pure parity.
    parity = [rest[0], rest[1], rest[0] ^ rest[1]]
    return dict(
        shared=net(mixed, common),
        copy=net(rest[:4], rest[0]),
        noise=net(rest[:4], common),
        explained=net(mixed, common, (common,)),
        parity=net(parity, rest[0]),
        parity_joint=net(parity, np.column_stack(rest[:2])),
    )
