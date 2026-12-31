"""Exact marginalization of a path of unlabelled local histories, synthetic only."""

import numpy as np
from base import ensure

K = 3


def normalize(x):
    return x / x.sum(-1, keepdims=True)


def symbols(signs):
    v = (signs > 0).astype(np.int64)
    # Down and up contexts. The first body has a separate start symbol.
    return v + 2 * np.column_stack((np.full(len(v), 2), v[:, :-1]))


def infer(sym, par, counts=False):
    pi, trans, emit = par
    rate = emit.reshape(K, 6).T[sym]
    alpha = np.empty_like(rate)
    logs = np.zeros(len(sym))
    pred = pi
    for t in range(sym.shape[1]):
        a = pred * rate[:, t]
        scale = a.sum(1, keepdims=True)
        logs += np.log2(scale[:, 0])
        alpha[:, t] = a / scale
        pred = alpha[:, t] @ trans
    beta = np.ones_like(alpha[:, 0])
    post = np.empty_like(alpha)
    pairs = np.zeros_like(trans)
    for t in reversed(range(sym.shape[1])):
        post[:, t] = normalize(alpha[:, t] * beta)
        if t:
            right = rate[:, t] * beta
            left = alpha[:, t - 1]
            before = right @ trans.T
            if counts:
                pairs += trans * (
                    (left / (left * before).sum(1, keepdims=True)).T @ right
                )
            beta = normalize(before)
    return post, logs, pairs


def fit(signs, seed, memory=True, steps=32):
    sym = symbols(signs)
    rng = np.random.default_rng(seed + 5000)
    p = np.ones(K) / K
    a = 0.85 * np.eye(K) + 0.15 / K if memory else np.tile(p, (K, 1))
    b = normalize(rng.uniform(0.2, 1.0, (K, 3, 2)))
    history = []
    for _ in range(steps):
        q, ll, counts = infer(sym, (p, a, b), True)
        history.append(float(ll.mean()))
        if memory:
            p = normalize(q[:, 0].sum(0) + 0.5)
            a = normalize(counts + 0.5)
        else:
            p = normalize(q.sum((0, 1)) + 0.5)
            a = np.tile(p, (K, 1))
        c = np.stack(
            [
                np.bincount(sym.ravel(), weights=q[:, :, k].ravel(), minlength=6)
                for k in range(K)
            ]
        )
        b = normalize(c.reshape(K, 3, 2) + 0.5)
    ensure(np.isfinite(history).all(), "fit")
    return (p, a, b), history


def trend(signs, par):
    # Calibration and scoring only, never fed back to the price network.
    return infer(symbols(signs), par)[:2]


def prices(x, rng, broad=False, uniform=False):
    n, t = x.shape
    size = rng.integers(1, 7, x.shape)
    if uniform:
        size[:] = 3
    a = rng.integers(1, 4, (n, 1)) if broad else 1
    step = x.astype(float) * size * a
    c = 10000.0 + np.cumsum(step, 1)
    o = c - step
    h = np.maximum(c, o) + a * rng.integers(1, 5, x.shape)
    low = np.minimum(c, o) - a * rng.integers(1, 5, x.shape)
    return np.stack((o, h, low, c), 2)


def world(n, seed, kind="mixed"):
    r = np.random.default_rng(seed)
    x = np.empty((n, 32), dtype=int)
    t = np.arange(32)
    cut = r.integers(7, 26, n)
    orientation = r.choice([-1, 1], (n, 1))
    if kind == "mixed":
        # A continuum of transition laws. No finite classes or preset taxonomy.
        law = r.uniform(0.02, 0.98, (n, 2))
        prev = r.integers(2, size=n)
        for j in range(32):
            law = np.where(r.random((n, 1)) < 0.065, r.uniform(0.02, 0.98, (n, 2)), law)
            prev = (r.random(n) < law[np.arange(n), prev]).astype(int)
            x[:, j] = 2 * prev - 1
    elif kind in ("one", "constant"):
        base = orientation * np.where(
            t < cut[:, None] if kind == "one" else np.ones((n, 32), bool), 1, -1
        )
        x = base * np.where(r.random((n, 32)) < 0.065, -1, 1)
    elif kind == "null":
        x = r.choice([-1, 1], (n, 32))
    else:
        raise ValueError(kind)
    q = prices(x, r, broad=kind == "one")
    return q, x, cut, orientation[:, 0]


def quartet(n, seed):
    # Same number of rising and falling bodies, total movement and opening.
    # Both neutral stretches return exactly to their own level.
    r = np.random.default_rng(seed)
    ramp = np.ones((n, 8), int)
    a = np.tile([1, -1], (n, 4)) * r.choice([-1, 1], (n, 1))
    b = np.tile([1] * 4 + [-1] * 4, (n, 1)) * r.choice([-1, 1], (n, 1))
    # Choose an origin once per family. Keep addresses for scoring only.
    shift = r.integers(32, size=n)
    addr = (np.arange(32) + shift[:, None]) % 32
    grid = np.arange(n)[:, None]
    charts = []
    for direction in (1, -1):
        for u, v in ((a, b), (b, a)):
            sequence = np.column_stack((direction * ramp, u, -direction * ramp, v))
            chart = np.empty_like(sequence)
            chart[grid, addr] = sequence
            charts.append(chart)
    x = np.stack(charts, 1).reshape(-1, 32)
    return prices(x, r, uniform=True), x, addr.repeat(4, 0)
