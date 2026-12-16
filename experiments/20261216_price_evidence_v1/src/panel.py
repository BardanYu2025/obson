"""A closing-window question. Integer lattice coordinates, no absolute level."""

import numpy as np


def canonical(q):
    # q in integer quote units. Never compute a scale over a masked gap.
    q = np.asarray(q, dtype=np.int64)
    if q.ndim != 3 or q.shape[-1] != 4 or not len(q) or q.shape[1] < 1:
        raise ValueError("shape")
    o, h, low, c = q.transpose(2, 0, 1)
    if (h < np.maximum(o, c)).any() or (low > np.minimum(o, c)).any():
        raise ValueError("OHLC")
    a = q - q[:, :1, :1]
    unit = np.maximum(1, np.gcd.reduce(np.abs(a).reshape(len(a), -1), axis=1))
    return a // unit[:, None, None]


def difference(x):
    return np.diff(x, axis=1, prepend=x[:, :1])


def facts(x):
    o, h, low, c = x.transpose(2, 0, 1)
    d = difference(c)
    d[:, 0] = c[:, 0] - o[:, 0]
    return np.stack([d, h - c, c - low, o - c, difference(h), difference(low)], -1)


def ordinal(x):
    return np.sign(facts(x)[:, :, 4:]).astype("i1")


def anchor_code(x):
    v = facts(x)
    sign = np.sign(v[:, :, 4:])
    z = 3 * (sign[:, :, 0] + 1) + sign[:, :, 1] + 1
    return (
        28 * z
        + 4 * (np.clip(v[:, :, 0], -3, 3) + 3)
        + 2 * (v[:, :, 1] > 0)
        + (v[:, :, 2] > 0)
    ).astype("u1")


def fixed_views(x):
    d, u, low, *_ = facts(x).transpose(2, 0, 1)

    def unpack(dc, a, b):
        c = dc.cumsum(1)
        return np.stack([c, c + a, c - b, c], -1)

    p = anchor_code(x) % 28
    r = unpack((p // 4).astype("i8") - 3, p // 2 % 2, p % 2)
    # 4+2+2 and 6+1+1 bit fixed encoders. Include a balanced 4-field block baseline.
    clip = unpack(np.clip(d, -8, 7), np.minimum(u, 3), np.minimum(low, 3))
    wide = unpack(np.clip(d, -32, 31), u > 0, low > 0)
    close = unpack(np.clip(d, -128, 127), 0, 0)
    # Direct fixed-rate competing codec with feedback. At each bar target a
    # quantized absolute close error instead of permanently losing the overshoot.
    c = x[:, :, 3]
    increments = np.empty_like(c)
    last = c[:, 0]
    for j in range(c.shape[1]):
        increments[:, j] = np.clip(c[:, j] - last, -8, 7)
        last = last + increments[:, j]
    feedback = unpack(increments, np.minimum(u, 3), np.minimum(low, 3))
    last = c[:, 0]
    for j in range(c.shape[1]):
        increments[:, j] = np.clip(c[:, j] - last, -3, 3)
        last = last + increments[:, j]
    feedback_guard = unpack(increments, u > 0, low > 0)
    b = x.reshape(len(x), -1, 4, 4)
    # One byte per field per four bars, repeated across the bin. Shared affine scale drops out.
    base = np.stack(
        [b[:, :, 0, 0], b[:, :, :, 1].max(2), b[:, :, :, 2].min(2), b[:, :, -1, 3]], -1
    )
    base = base - base.min((1, 2), keepdims=True)
    packed = np.rint(
        255.0 * base / np.maximum(1, base.max((1, 2), keepdims=True))
    ).astype("u1")
    return dict(
        raw=x,
        close=close,
        anchor=r,
        delta422=clip,
        feedback422=feedback,
        feedback_guard=feedback_guard,
        delta611=wide,
        block4=packed.astype("i8").repeat(4, 1),
    )


def question(x, starts, sign, left, right):
    """Return [event class, first outside extreme, first outside close].
    0 nothing, 1 extreme only, 2 immediate close, 3 later close. End sentinel=right.
    """
    if (
        sign not in (1, -1)
        or np.any(starts < 0)
        or np.any(starts + left + right > x.shape[1])
    ):
        raise ValueError("query")
    idx = starts[:, None] + np.arange(left + right)
    side = x[np.arange(len(x))[:, None], idx, 1 if sign > 0 else 2] * sign
    prior = side[:, :left].max(1, keepdims=True)
    close = x[np.arange(len(x))[:, None], idx[:, left:], 3] * sign

    def first(mask):
        return np.where(mask.any(1), np.argmax(mask, axis=1), right)

    t = first(side[:, left:] > prior)
    s = first(close > prior)
    if (s < t).any():
        raise ValueError("price outside envelope")
    k = np.select([t == right, s == right, s == t], [0, 1, 2], 3)
    return np.stack([k, t, s], 1)


def grade(y, guess):
    correct = (y == guess).all(1)
    return dict(
        joint=correct,
        kind=y[:, 0] == guess[:, 0],
        extreme=y[:, 1] == guess[:, 1],
        settle=y[:, 2] == guess[:, 2],
    )


def bootstrap(y, block, hits, other=None):
    levels = np.unique(block)
    classes = y[:, 0, None] == np.arange(4)
    m = np.stack([classes[block == k].sum(0) for k in levels])
    v = (
        hits.astype(float)
        if other is None
        else hits.astype(float) - other.astype(float)
    )
    a = np.stack([(classes[block == k] * v[block == k, None]).sum(0) for k in levels])
    if m.sum(0).min() == 0:
        return None
    weights = np.random.default_rng(1616951).multinomial(
        len(m), np.ones(len(m)) / len(m), 3000
    )
    den = weights @ m
    keep = (den > 0).all(1)
    reps = ((weights[keep] @ a) / den[keep]).mean(1)
    if not len(reps):
        return None
    per = a.sum(0) / m.sum(0)
    return dict(
        macro=float(per.mean()),
        by_class=per.tolist(),
        valid=len(reps),
        ci95=np.quantile(reps, [0.025, 0.975]).tolist(),
        n=m.tolist(),
        success=a.tolist(),
    )


def score(y, pred, block):
    fields = grade(y, pred)
    row = bootstrap(y, block, fields["joint"])
    if row is None:
        return None
    for name, v in fields.items():
        row[name] = float(v.mean())
    row["order_macro"] = float(
        np.mean([fields["kind"][y[:, 0] == k].mean() for k in [2, 3]])
    )
    return row
