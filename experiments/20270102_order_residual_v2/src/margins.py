import numpy as np
from base import ensure


def additive(h):
    # Keep all 2-way margins. Zero third log contrast is exactly additive conditional logits.
    sign = np.array([1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0]).reshape(2, 2, 2)
    low = -h[:, sign > 0].min(1)
    r = h[:, sign < 0].min(1)
    for _ in range(42):
        mid = (low + r) * 0.5
        d = h + mid[:, None, None, None] * sign
        g = (np.log(d) * sign).sum((1, 2, 3))
        low, r = np.where(g < 0, mid, low), np.where(g < 0, r, mid)
    z = h + ((low + r) * 0.5)[:, None, None, None] * sign
    ensure((z > 0).all(), "positive")
    for axis in (1, 2, 3):
        ensure(np.allclose(z.sum(axis), h.sum(axis), rtol=0, atol=1e-7), "margins")
    ensure(np.max(np.abs((np.log(z) * sign).sum((1, 2, 3)))) < 1e-5, "logits")
    return z


def project(table):
    # table[C,4,4w,4w]: strict comparisons, ties in both directions remain zero
    n = table.shape[-1] // 4
    t = table.reshape(-1, n, 4, n, 4)
    ix = np.arange(n)
    diagonal = t[:, ix, :, ix, :].transpose(1, 0, 2, 3).mean(1)
    invariant = np.zeros_like(t)
    if n > 1:
        off = (t.sum(axis=(1, 3)) - n * diagonal) / (n * (n - 1))
        invariant[:] = off[:, None, :, None, :]
    invariant[:, ix, :, ix, :] = diagonal[:, None, :, :].transpose(1, 0, 2, 3)
    return invariant.reshape(table.shape)


def channels(tab):
    n = tab.shape[-1]
    invariant = project(tab)
    ordered = tab - invariant
    interior = np.zeros_like(tab)
    if n > 8:
        q = tab[..., 4:-4, 4:-4]
        interior[..., 4:-4, 4:-4] = q - project(q)
    return dict(all=tab, bag=invariant, order=ordered, inside=interior)


def sums(m, y, weights, side, levels):
    # use integer quotes directly, every strict comparison of the 4w values
    n = y.shape[1]
    idx = 4 * m[:, 2] + m[:, side]
    order = np.argsort(idx)
    den = np.bincount(idx, weights=weights, minlength=levels * 4)
    h = np.zeros((levels * 4, n, n), float)
    first = 0
    for key, count in enumerate(np.bincount(idx, minlength=levels * 4)):
        for a in range(first, first + count, 4096):
            ids = order[a : min(first + count, a + 4096)]
            v = y[ids]
            h[key] += np.einsum(
                "i,ijk->jk", weights[ids], v[:, :, None] > v[:, None, :]
            )
        first += count
    ensure((den > 0).all(), "unseen stratum")
    ensure(
        np.allclose(den.reshape(levels, 4), den.reshape(levels, 4)[:, :1]), "balance"
    )
    positive = h.reshape(levels, 4, n, n)
    return np.stack((den.reshape(levels, 4, 1, 1) - positive, positive), -1)


def mean(t):
    return t[..., 1] / t.sum(-1)


def book(t):
    # +1 per outcome. Preserve the same pairwise margins on that smoothed table.
    a = t + 1.0
    c, b, n, _, _ = a.shape
    x = a.transpose(0, 2, 3, 1, 4).reshape(-1, 2, 2, 2)
    p0 = additive(x).reshape(c, n, n, b, 2).transpose(0, 3, 1, 2, 4)
    return mean(a), mean(p0)


SIG = np.array([1.0, -1.0, -1.0, 1.0])


def delta(t):
    return np.einsum("abcd,b->acd", t, SIG * 0.25)


def inner(a, b):
    n = a.shape[-1]
    return (a * b).sum((-2, -1)) / (n * (n - 1))


def score(p, q, y):
    # Gain for joint vs comparison q. One binary event per ordered price pair.
    n = p.shape[-1]
    bits = y * np.log2(p / q) + (1 - y) * np.log2((1 - p) / (1 - q))
    return (bits.sum((-2, -1)) - np.trace(bits, axis1=-2, axis2=-1)) / (n * (n - 1))


def effects(m, y, side, table):
    p, q = table
    n = p.shape[-1]
    t = channels(delta(p))
    null = channels(delta(q))
    base = p.mean(1, keepdims=True)
    left = np.repeat(p.reshape(len(p), 2, 2, n, n).mean(2), 2, axis=1)
    right = np.tile(p.reshape(len(p), 2, 2, n, n).mean(1), (1, 2, 1, 1))
    linear = {
        key: channels(np.einsum("abcd,b->acd", p, np.array(signs) * 0.25))
        for key, signs in [("left", [-1, -1, 1, 1]), ("right", [-1, 1, -1, 1])]
    }
    results = {}
    for start in range(0, len(y), 2048):
        part = slice(start, min(start + 2048, len(y)))
        z = m[part, 2]
        k = m[part, side]
        u = y[part]
        v = (u[:, :, None] > u[:, None, :]).astype(float)
        sign = SIG[k]

        def gain(d, sign):
            return 2 * sign * inner(d[z], v) - inner(d, d)[z]

        def put(name, vals):
            if name not in results:
                results[name] = np.empty(len(y))
            results[name][part] = vals

        for label in t:
            h = gain(t[label], sign)
            put(label, h)
            put(label + "_over_odds", h - gain(null[label], sign))
        for label in t:
            g = 0.0
            for name, phase in [("left", 2 * (k // 2) - 1), ("right", 2 * (k % 2) - 1)]:
                v1 = gain(linear[name][label], phase)
                g = g + v1
                if label == "order":
                    put("single_" + name, v1)
            put("sum_" + label, g)
        if side == 3:
            actual = p[z, k]
            for label, ctl in [
                ("odds", q[z, k]),
                ("background", base[z, 0]),
                ("left", left[z, k]),
                ("right", right[z, k]),
            ]:
                put("log_" + label, score(actual, ctl, v))
    ensure(
        np.allclose(
            results["all"], results["order"] + results["bag"], atol=1e-10, rtol=0
        ),
        "orthogonal",
    )
    return results
