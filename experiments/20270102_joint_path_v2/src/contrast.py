"""Finite, auditable comparisons of probability laws. Only NumPy."""

import numpy as np
from base import ensure


def odds_null(table, group):
    """2x2xY. Maximum entropy at fixed AY, BY, AB x group(Y)."""
    h = np.asarray(table, float)
    ensure(h.shape == (4, len(group)) and (h > 0).all(), "positive cells required")
    ids = np.unique(group, return_inverse=True)[1]
    out = h.copy()
    # Conditional on each y keep the 2x2 margins, vary only the diagonal.
    # Specialise to a common OR within each group. Iterative proportional fitting.
    target = np.stack([np.bincount(ids, weights=row) for row in h])
    want_a = h.reshape(2, 2, -1).sum(1, keepdims=True)
    want_b = h.reshape(2, 2, -1).sum(0, keepdims=True)
    out.fill(1.0)
    v = out.reshape(2, 2, -1)
    for i in range(5000):
        v *= want_a / v.sum(1, keepdims=True)
        v *= want_b / v.sum(0, keepdims=True)
        current = np.stack([np.bincount(ids, weights=row) for row in out])
        out *= (target / current)[:, ids]
        if (
            i % 5 == 0
            and max(
                abs(v.sum(1, keepdims=True) - want_a).max(),
                abs(v.sum(0, keepdims=True) - want_b).max(),
            )
            < 1e-8
        ):
            break
    else:
        raise ValueError("odds fitting failure")
    ensure(
        np.max(
            np.abs(np.stack([np.bincount(ids, weights=row) for row in out]) - target)
        )
        < 1e-7,
        "joint margins",
    )
    r = np.array([1, -1, -1, 1]) @ np.log(out)
    ensure(
        np.max(abs(r - np.bincount(ids, weights=r)[ids] / np.bincount(ids)[ids]))
        < 1e-7,
        "residual odds",
    )
    return out


def word(v):
    n, w, _ = v.shape
    a = v.reshape(n, 4, w // 4, 4)
    return np.sign(a[:, :, -1, 3] - a[:, :, 0, 0]).astype(np.int64)


def code(s):
    return (s + 1) @ np.array([27, 9, 3, 1])


def word_groups():
    x = np.indices((3, 3, 3, 3)).reshape(4, -1).T - 1
    ensure(np.array_equal(code(x), np.arange(81)), "ordering")
    bag = code(np.sort(x, axis=1))
    fixed = x.copy()
    fixed[:, 1:3] = np.sort(fixed[:, 1:3], axis=1)
    return dict(odds=np.zeros(len(x), int), bag=bag, ends=code(fixed))


def scores(early, later):
    # One whole four-letter path per quadrant. Score all 81 outcomes.
    h = np.stack([np.bincount(k, minlength=81) for k in early.T]) + 1.0
    p = h / h.sum(1, keepdims=True)
    ctl = {
        k: odds_null(h, g) / h.sum(1, keepdims=True) for k, g in word_groups().items()
    }
    ctl.update(
        background=np.broadcast_to(p.mean(0), p.shape),
        left=np.repeat(p.reshape(2, 2, 81).mean(1), 2, axis=0),
        right=np.tile(p.reshape(2, 2, 81).mean(0), (2, 1)),
    )
    rows = np.arange(4)
    ans = {}
    for k, q in ctl.items():
        ensure(np.allclose(q.sum(1), 1, rtol=0, atol=1e-8), "law")
        ans["bits_" + k] = np.log2(p / q)[rows, later].mean(1)
        if k in ("odds", "ends"):
            # derivative of bit saving for q+t(p-q) at t=0, no tuning
            ans["slope_" + k] = (p / q - 1)[rows, later].mean(1) / np.log(2)
    ans["bits_base"] = np.log2(ctl["odds"] / ctl["background"])[rows, later].mean(1)
    ans["seen"] = ((h[rows, later] > 1) * 1.0).mean(1)
    return ans


def distance(x, y):
    # Euclidean, not squared. Avoid cancellation at identical integer coordinates.
    aa = (x * x).sum(1)[:, None]
    bb = (y * y).sum(1)[None, :]
    sq = aa + bb - 2 * (x @ y.T)
    if not (
        np.issubdtype(x.dtype, np.integer)
        or (
            np.max(np.abs(x)) <= 2
            and np.all(x == np.rint(x))
            and np.all(y == np.rint(y))
        )
    ):
        i, j = np.nonzero(sq <= 1e-12 * (aa + bb))
        for t in range(0, len(i), 4096):
            a, b = i[t : t + 4096], j[t : t + 4096]
            sq[a, b] = ((x[a] - y[b]) ** 2).sum(1)
    return np.sqrt(np.maximum(0, sq))


def energy(early, later, joined):
    """Inner product of two centred signed measures on independent periods."""
    a, b = early.astype(float), later.astype(float)
    if joined:
        a = np.stack([a[:, 0] + a[:, 3], a[:, 1] + a[:, 2]], axis=1)
        b = np.stack([b[:, 0] + b[:, 3], b[:, 1] + b[:, 2]], axis=1)
        c = np.array([1.0, -1.0])
    else:
        c = np.array([0.5, -0.5, -0.5, 0.5])
    # k=-||x-y||/2 on contrasts of mass zero.
    out = np.zeros(len(b))
    for i in range(len(c)):
        for j in range(len(c)):
            for t in range(0, len(b), 256):
                d = distance(b[t : t + 256, j], a[:, i])
                out[t : t + len(d)] -= 0.5 * c[i] * c[j] * d.mean(1)
    return out


def paths(y):
    # Ratios are computed on the withheld response only, never passed into views.
    u = y.astype(float)
    op, hi, lo, cl = u.transpose(2, 0, 1)
    gap = np.zeros_like(op)
    gap[:, 1:] = np.log(op[:, 1:] / cl[:, :-1])
    X = np.stack(
        (
            gap,
            np.log(cl / op),
            np.log(hi / np.maximum(op, cl)),
            np.log(np.minimum(op, cl) / lo),
        ),
        axis=-1,
    )
    return X.reshape(len(u), -1) * 1e4


def representations(y):
    # n x four cells x w x OHLC
    n, _, w, _ = y.shape
    v = y.reshape(-1, w, 4)
    s = word(v)
    inner = v[:, w // 4 : 3 * w // 4]
    return {
        k: q.reshape(n, 4, -1)
        for k, q in dict(
            price=paths(v), inner=paths(inner), direction=s, mid_sign=s[:, 1:3]
        ).items()
    }


def evaluate(x, y):
    a, b = representations(x), representations(y)
    ans = scores(code(a["direction"]), code(b["direction"]))
    for k in a:
        ans["sum_" + k] = energy(a[k], b[k], True)
        ans["raw_" + k] = energy(a[k], b[k], False)
    return ans
