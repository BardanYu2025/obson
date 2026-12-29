"""Scale-preserving construction from fixed training windows."""

import numpy as np

SPANS = (96, 192, 384)
WIDTH = 8
BATCH = 256


def diff(x):
    """Corners are 00, 01, 10, 11. Subtract in float64."""
    a, b, c, d = np.asarray(x, dtype=np.float64)
    return (d - c) - (b - a)


def hinge(a, b):
    return np.maximum(b - a, 0.0)


def sites(q, start, stop, side):
    # Integer quote codes. Downside is measured in the direction of -low.
    col = 1 if side == 1 else 2
    body = np.maximum(side * q[:, :, 0], side * q[:, :, 3])
    field = side * q[:, :, col]
    focus = stop - WIDTH
    row = np.arange(len(q))
    at = focus + field[:, focus:stop].argmax(1)
    top = field[row, at]
    candidates = field[:, start:focus]
    valid = body[:, start:focus] <= top[:, None]
    donor = start + np.where(valid, candidates, np.iinfo("i8").min).argmax(1)
    new = field[row, donor]
    ok = (new > top) & (body[row, donor] <= top)
    return at, donor, ok


def design(q, n, side):
    assert n in SPANS and side in (1, -1)
    j = 512 - n // 2
    a, u, first = sites(q, 512 - n, j, side)
    b, v, second = sites(q, j, 512, side)
    ok = first & second
    loc = np.stack([a, u, b, v], 1)[ok]
    assert (loc[:, 1] < loc[:, 0]).all() and (loc[:, 3] < loc[:, 2]).all()
    assert (loc[:, 0] < loc[:, 3]).all()
    vals = side * q[ok][np.arange(len(loc))[:, None], loc, 1 if side == 1 else 2]
    a0, a1, b0, b1 = vals.T
    assert (a0 < a1).all() and (b0 < b1).all()
    tied = (a0 == b0) | (a0 == b1) | (a1 == b0) | (a1 == b1)
    # A real change in crossing the reference as a function of BOTH switches.
    changes = (b0 > a0).astype(int) + (b1 > a0) + (b0 > a1) + (b1 > a1)
    signal = (~tied) & ((changes == 1) | (changes == 3))
    null = (~tied) & ((changes == 0) | (changes == 4))
    y = side * np.log(np.abs(vals).astype(float))
    overlap = np.maximum(0, np.minimum(y[:, 1], y[:, 3]) - np.maximum(y[:, 0], y[:, 2]))
    corners = [hinge(y[:, i], y[:, j]) for i in (0, 1) for j in (2, 3)]
    assert np.max(np.abs(overlap + diff(corners)), initial=0) < 1.0e-12
    assert (overlap[signal] > 0).all() and (overlap[null] == 0).all()
    return (
        ok,
        loc,
        dict(switch=signal, separated=null, tie=tied, nested=(~tied) & (changes == 2)),
    )


def intervention(q, loc, side, first, last, exchange):
    y = q.copy()
    row = np.arange(len(q))
    col = 1 if side == 1 else 2
    for on, (i, j) in [(first, (0, 1)), (last, (2, 3))]:
        if on:
            p, r = loc[:, i], loc[:, j]
            y[row, p, col] = q[row, r, col]
            if exchange:
                y[row, r, col] = q[row, p, col]
    assert (y[..., 1] >= np.maximum(y[..., 0], y[..., 3])).all()
    assert (y[..., 2] <= np.minimum(y[..., 0], y[..., 3])).all()
    assert np.array_equal(y[:, :, [0, 3]], q[:, :, [0, 3]])
    return y


def features(q):
    # NumPy reproduction of price coordinates, not a call to the real model.
    x = q.astype("f8") / 1e4
    log = 1.0e4 * np.log(x / x[:, :1, :1])
    step = np.abs(log[:, 1:, 0] - log[:, :-1, 3])
    s = ((log[:, :, 1] - log[:, :, 2]).sum(1) + step.sum(1)) / 512
    s = np.where(s == 0, 1.0, s).astype("f4")
    return s, (log / s[:, None, None]).astype("f4")


def check(q, loc, side, exchange):
    scale, views = [], []
    for a, b in ((0, 0), (0, 1), (1, 0), (1, 1)):
        v = intervention(q, loc, side, a, b, exchange)
        s, y = features(v)
        scale.append(s)
        views.append(y)
    same = (np.stack(scale) == scale[0]).all(0)
    z = np.stack(views).astype("f8").reshape(4, len(q), 2048)

    def norm(t):
        return np.linalg.norm(t, axis=1)

    extent = norm(z[1] - z[0]) + norm(z[2] - z[0])
    assert (extent > 0).all()
    ratio = norm(diff(z)) / extent
    if exchange:
        assert (ratio[same] == 0).all()
    return same, ratio


def support(summary, ix, row, product, end):
    chosen = ix[row]
    blocks = end[chosen] // (28 * 1440)
    keys, count = np.unique(blocks, return_counts=True)
    eff = float(len(chosen) ** 2 / (count @ count)) if len(keys) else 0.0
    p = len(np.unique(product[chosen]))
    summary.update(
        n=len(chosen),
        products=p,
        blocks=len(keys),
        effective=eff,
        sufficient=bool(len(chosen) >= 60 and p >= 6 and eff >= 12),
    )
