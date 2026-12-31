"""Only numpy. Current-window rank and the observable payoff of splitting a candle."""

import numpy as np
from base import ensure

OLD = 28
N = 32
K = 2


def layout(tape):
    # [batch,32,width,4], first 28 are candidates, final 4 are four queries.
    ensure(tape.ndim == 4 and tape.shape[1] == N and tape.shape[-1] == 4, "size")
    return np.stack(
        (
            tape[:, :, 0, 0],
            tape[..., 1].max(-1),
            tape[..., 2].min(-1),
            tape[:, :, -1, 3],
        ),
        -1,
    )


def outcomes(tape, transfer=True):
    # A query is one reference price; the model views all 32 completed candles.
    close = tape[:, None, :OLD, :, 3]
    ref = tape[:, OLD:, None, -1:, 3]
    f = np.sign(close - ref).astype(np.float32)
    # Compare mean-square representation using the exact local mean vs 4 means.
    quarter = f.reshape(*f.shape[:-1], 4, -1).mean(-1)
    gain = quarter.var(-1)
    if not transfer:
        return gain
    # Strict departure and return on ordered triples, excluding ties from numerator.
    up, down = f > 0, f < 0

    def count(s, middle):
        a = s.cumsum(-1)
        return (a * middle * (a[..., -1:] - a)).sum(-1)

    n = f.shape[-1]
    back = (count(up, down) + count(down, up)) / (n * (n - 1) * (n - 2) // 6)
    return gain.astype("f8"), back


def rules(x):
    # Preview only. Even a known high/low gives no time address within this bar.
    o, h, l, c = (v[:, None, :OLD].astype("f8") for v in x.transpose(2, 0, 1))
    q = x[:, OLD:, 3, None]
    s = h - l
    cross = ((h >= q) & (l <= q)).astype("f8")
    middle = (1 - np.abs(h + l - 2 * q) / np.maximum(s, 1)).clip(0, 1) * cross * (s > 0)
    side = np.sign(o - q) != np.sign(c - q)
    return dict(
        range=np.broadcast_to(s, cross.shape),
        cross=cross,
        center=middle,
        move=side.astype("f8") + middle / 2,
        end=(np.abs(np.sign(c - q) - np.sign(o - q)) + cross) / 3,
    )


def choose(score):
    # Exact expected inclusion probability for uniform random ties at the cutoff.
    ensure(score.shape[-2:] == (4, OLD) and np.isfinite(score).all(), "score")
    t = np.partition(score, -K, axis=-1)[..., -K : -K + 1]
    a, eq = score > t, score == t
    return a + eq * ((K - a.sum(-1, keepdims=True)) / eq.sum(-1, keepdims=True))


def payoff(v, y):
    return (v * y).sum(-1).mean(1)


def detail(best, y):
    # Last and first query, unique winner only, keep tie coverage separate.
    z = y[:, [0, -1]]
    ok = ((z == z.max(-1, keepdims=True)).sum(-1) == 1).all(-1)
    winner = z.argmax(-1)
    diff = winner[:, 0] != winner[:, 1]
    good = np.take_along_axis(best[:, [0, -1]], winner[..., None], -1)[..., 0].prod(-1)
    return np.stack([ok & diff, good * (ok & diff), ok & ~diff, good * (ok & ~diff)], 1)


def summarize(g, b, scores):
    scores = dict(
        scores,
        best=g,
        best_return=b,
        fixed=np.broadcast_to(g.mean(1, keepdims=True), g.shape),
    )
    v = {}
    for name, score in scores.items():
        p = choose(score)
        other = (p.sum(1, keepdims=True) - p) / 3
        first = (score == score.max(-1, keepdims=True)).astype("f8")
        first /= first.sum(-1, keepdims=True)
        v[name] = np.column_stack(
            (
                payoff(p, g),
                payoff(p, b),
                payoff(other, g),
                payoff(other, b),
                detail(first, g),
                p.mean(1),
            )
        )
    return v


def aggregate(rows):
    base = rows["best"][:, 0].sum()
    aux = rows["best_return"][:, 1].sum()
    ensure(min(base, aux) > 0, "support")
    out = {}
    for name, value in rows.items():
        a = value.sum(0)
        freq = a[8:] / (K * len(value))
        out[name] = dict(
            gain=float(a[0] / base),
            back=float(a[1] / aux),
            swap=float((a[0] - a[2]) / base),
            swap_back=float((a[1] - a[3]) / aux),
            flips=int(a[4]),
            keeps=int(a[6]),
            both_flip=float(a[5] / a[4]) if a[4] else None,
            both_keep=float(a[7] / a[6]) if a[6] else None,
            max_share=float(freq.max()),
            by_place=freq.tolist(),
        )
    return dict(
        n=len(rows["best"]),
        oracle=base / len(rows["best"]),
        oracle_back=aux / len(rows["best"]),
        zero_gain=int((rows["best"][:, 0] == 0).sum()),
        scores=out,
    )


def conditional_null(tape):
    # Exact expected quarter variance after uniformly permuting interior bars.
    # Keep both boundary bars fixed, hence identical complete coarse input.
    s = np.sign(tape[:, None, :OLD, :, 3] - tape[:, OLD:, None, -1:, 3]).astype("f8")
    width = s.shape[-1]
    n = width - 2
    m = width // 4
    k = np.array([m - 1, m, m, m - 1], dtype="f8")
    fixed = np.zeros(s.shape[:-1] + (4,))
    fixed[..., 0] = s[..., 0]
    fixed[..., -1] = s[..., -1]
    pool = s[..., 1:-1]
    mu = (fixed + k * pool.mean(-1, keepdims=True)) / m
    var = pool.var(-1, keepdims=True) * k * (n - k) / (n - 1) / m**2
    return mu.var(-1) + var.mean(-1)


def chance_bound(a):
    # Average regret lower bound over the original chart and a legal
    # rearrangement with identical previews. Optimize once vs separately.
    y = outcomes(a, False).astype("f8")
    t = a.copy()
    idx = np.arange(a.shape[-2])
    idx[1:-1] = np.r_[idx[1:-1:2], idx[2:-1:2]]
    t[:, :OLD] = t[:, :OLD, idx]
    z = outcomes(t, False).astype("f8")
    ensure(np.array_equal(layout(a), layout(t)), "preview changed")

    def value(g):
        return payoff(choose(g), g)

    return np.stack((value(y) + value(z), value(y + z)), axis=1)


def recoverable(tape):
    # Unconditional arithmetic stress, assuming every C incl. reference
    # reconstructed within .5 log bp and no quote-grid rounding.
    x = tape[:, None, :OLD, :, 3]
    q = tape[:, OLD:, None, -1:, 3]
    hi = x > q * np.exp(1.0e-4) * (1 + 1e-12)
    lo = x < q * np.exp(-1.0e-4) * (1 - 1e-12)
    shape = (*hi.shape[:-1], 4, -1)
    a = 2 * hi.reshape(shape).mean(-1) - 1
    b = 1 - 2 * lo.reshape(shape).mean(-1)
    # Lower by independent pair differences, upper by vertices of the box.
    lower = np.zeros(a.shape[:-1])
    for i in range(4):
        for j in range(i):
            lower += (
                np.maximum(np.maximum(a[..., i] - b[..., j], a[..., j] - b[..., i]), 0)
                ** 2
                / 16
            )
    upper = np.zeros_like(lower)
    for code in range(16):
        v = np.where(((code >> np.arange(4)) & 1).astype(bool), a, b)
        upper = np.maximum(upper, v.var(-1))
    g = outcomes(tape, False)
    ensure((lower <= g + 1e-10).all() and (g <= upper + 1e-10).all(), "bounds")
    i, j = np.triu_indices(OLD, 1)
    best = lower.argsort(-1)[..., -3:]
    m = np.zeros_like(lower[..., i])
    for ix in range(3):
        v = best[..., ix, None]
        m = np.where((v != i) & (v != j), np.take_along_axis(lower, v, -1), m)
    possible = np.minimum(upper[..., i], upper[..., j]) + 1.0e-10 >= m
    floor = np.where(possible, g[..., i] + g[..., j], np.inf).min(-1)
    ensure(np.isfinite(floor).all(), "no pair")
    return floor.mean(-1)
