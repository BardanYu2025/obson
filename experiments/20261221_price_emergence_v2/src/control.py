import numpy as np


def bars(prices):
    p = 1e4 * np.log(prices)
    o, h, l, c = p.transpose(2, 0, 1)
    levels = p - p[:, 0:1, 0:1]
    r = np.diff(c, axis=1, prepend=o[:, :1])
    fields = np.stack((r, o - c, h - np.maximum(c, o), np.minimum(c, o) - l), -1)
    return levels, fields


def cos(a, b):
    a = a.reshape(len(a), -1)
    b = b.reshape(len(b), -1)
    return (a * b).sum(1) / np.maximum(
        1.0e-14, np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    )


def margin(x):
    return cos(x[::3], x[1::3]) - cos(x[::3], x[2::3])


def visible(prices):
    # Only intrablock returns in the question and in its independent answer.
    p = prices.reshape(len(prices), 64, 8, 4)
    y = bars(p.reshape(-1, 8, 4))[1].reshape(len(prices), 64, 8, 4)
    return y[:, ::2], y[:, 1::2]


def vol(x):
    r = np.sqrt(np.mean(x[..., 0] ** 2, 2))
    return r - r.mean(1, keepdims=True)


def triplets(idx, p, block, minute):
    rows = []
    for pr in np.unique(p):
        for day in np.unique(block[p == pr]):
            a = np.flatnonzero((p == pr) & (block == day))
            a = a[np.lexsort((idx[a], minute[a]))]
            rows.extend(a[: len(a) // 3 * 3].reshape(-1, 3).tolist())
    ix = np.array(rows)
    assert np.unique(ix).size == ix.size
    return ix


def bootstrap(v, b, stat):
    dates, inv = np.unique(b, return_inverse=True)
    total = np.zeros((len(dates), v.shape[1]))
    np.add.at(total, inv, v)
    n = np.bincount(inv)
    assert len(dates) > 1
    ids = np.random.default_rng(3371).integers(0, len(dates), size=(10000, len(dates)))
    weights = np.stack([np.bincount(row, minlength=len(dates)) for row in ids])
    dist = stat(weights @ total / (weights @ n)[:, None])
    return dict(
        estimate=stat(v.mean(0, keepdims=True))[0].tolist(),
        interval=np.quantile(dist, [0.005, 0.995], axis=0).tolist(),
        count=len(v),
        blocks=len(n),
        effective=float(len(b) ** 2 / (n @ n)),
    )
