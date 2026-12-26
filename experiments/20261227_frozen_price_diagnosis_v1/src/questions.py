"""Array-only price interventions and natural order questions."""

import numpy as np


def candidates(x):
    # [batch, 8, 4]. An exchange must move a unique extreme across the other.
    o, h, low, c = x.transpose(2, 0, 1)
    top = h.argmax(1)
    bottom = low.argmin(1)
    good = (
        ((h == h.max(1, keepdims=True)).sum(1) == 1)
        & ((low == low.min(1, keepdims=True)).sum(1) == 1)
        & (top != bottom)
    )

    def move(val, a, b, body):
        far = (np.arange(x.shape[1])[None, :] - b[:, None]) * (a - b)[:, None] < 0
        # Candidate's previous high will replace the maximum at its old position.
        return far & (val >= body[np.arange(len(a)), a, None]) & good[:, None]

    high = move(h, top, bottom, np.maximum(o, c))
    low = move(-low, bottom, top, np.maximum(-o, -c))
    return top, bottom, high, low


def switched(x):
    i, j, a, b = candidates(x)
    a1 = a.any(1)
    idx = np.flatnonzero(a1 | b.any(1))
    q = np.where(a1, 1, 2)[idx]
    left = np.where(a1, i, j)[idx]
    right = np.where(a1, a.argmax(1), b.argmax(1))[idx]
    y = x[idx].copy()
    k = np.arange(len(idx))
    y[k, left, q], y[k, right, q] = x[idx, right, q], x[idx, left, q]
    assert (y[:, :, 1] >= np.maximum(y[:, :, 0], y[:, :, 3])).all()
    assert (y[:, :, 2] <= np.minimum(y[:, :, 0], y[:, :, 3])).all()
    assert np.array_equal(np.sort(y, axis=1), np.sort(x[idx], axis=1))
    assert ((y[:, :, 1].argmax(1) - y[:, :, 2].argmin(1)) * (i[idx] - j[idx]) < 0).all()
    return idx, y


def choose(q, fixed=False):
    x = q.reshape(len(q), 64, 8, 4)
    _, _, h, low = candidates(x.reshape(-1, 8, 4))
    valid = (h | low).any(-1).reshape(len(q), 64)
    if fixed:
        ids = np.flatnonzero(valid[:, 1] & valid[:, 62])
        return ids, np.tile([1, 62], (len(ids), 1))
    ids = np.flatnonzero(valid[:, :16].any(-1) & valid[:, -16:].any(-1))
    return ids, np.stack(
        [valid[ids, :16].argmax(1), 48 + valid[ids, -16:].argmax(1)], 1
    )


def facts(q, addr):
    x = q.reshape(len(q), 64, 8, 4)[np.arange(len(q))[:, None], addr]
    return np.sign(x[..., 1].argmax(-1) - x[..., 2].argmin(-1))


def variant(q, addr, j):
    y = q.copy()
    for i in range(2):
        if j & (1 << i):
            block = y.reshape(len(q), 64, 8, 4)
            ix = np.arange(len(q)), addr[:, i]
            k, alt = switched(block[ix])
            assert len(k) == len(q)
            block[ix] = alt
    assert np.array_equal(y[:, :, [0, 3]], q[:, :, [0, 3]])
    assert np.array_equal(
        facts(y, addr), facts(q, addr) * [(-1 if j & 1 else 1), (-1 if j & 2 else 1)]
    )
    return y


def first_hit(x):
    a = x[:, :256]
    h, low = a[:, :, 1], a[:, :, 2]
    hi, lo = h.argmax(1), low.argmin(1)
    unique = ((h == h.max(1, keepdims=True)).sum(1) == 1) & (
        (low == low.min(1, keepdims=True)).sum(1) == 1
    )
    cell = np.where(
        hi == lo, -1, 2 * (a[:, -1, 3] >= a[:, 0, 0]).astype(int) + (hi < lo)
    )
    return cell, unique


def coverage(data):
    result = {}
    for tag in ("calibration", "development"):
        rows = data.full[tag, 1]
        q, _ = data.arrays(rows)
        cell, _ = first_hit(q)
        stats = {"native": len(q), "strata": [int((cell == a).sum()) for a in range(4)]}
        for fixed, name in [(False, "conditional"), (True, "fixed")]:
            ids, addr = choose(q, fixed)
            blocks, n = np.unique([rows[i][3] for i in ids], return_counts=True)
            y = facts(q[ids], addr).prod(1)
            stats[name] = dict(
                n=len(ids),
                blocks=len(blocks),
                effective=float(len(ids) ** 2 / (n @ n)) if len(ids) else 0.0,
                products=len({rows[i][0] for i in ids}),
                negative=int((y < 0).sum()),
            )
        result[tag] = stats
    return result
