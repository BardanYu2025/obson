import numpy as np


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
