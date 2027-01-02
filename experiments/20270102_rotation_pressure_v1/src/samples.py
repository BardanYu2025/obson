"""Price fields and fixed block resampling, extracted from 251."""

import numpy as np
from base import ensure


def fields(p):
    """p has four relative log prices in bp, first open zero."""
    o, h, low, c = np.moveaxis(p, -1, 0)
    prev = np.concatenate([o[..., :1], c[..., :-1]], axis=-1)
    return np.stack((c - prev, o - prev, h - low, h + low - o - c), axis=-1)


def prices(bars):
    return np.log(bars / bars[..., :1, :1]) * 1.0e4


def streams(rows, ix, n):
    for start in range(0, len(rows), 256):
        raw = np.stack([r[3] for r in rows[start : start + 256]])
        sel = ix[(ix[:, 0] >= start) & (ix[:, 0] < start + len(raw))].copy()
        sel[:, 0] -= start
        ind = sel[:, 0, None], sel[:, 1, None] + np.arange(-1, n)
        ensure(np.all(np.diff(raw[ind][:, :, 0], axis=1) == 1), "session")
        p = prices(raw[:, :, 1:])
        yield p, fields(p), sel


def local(x, ix, n):
    return x[ix[:, 0, None], ix[:, 1, None] + np.arange(n)]


def block(meta, values):
    _, b = np.unique(meta[:, 2], return_inverse=True)
    _, p = np.unique(meta[:, 3], return_inverse=True)
    size = np.bincount(b)
    count = len(size)
    eff = float(len(b) ** 2 / (size @ size))
    enough = len(p) >= 500 and eff >= 16 and count >= 16 and len(np.unique(p)) >= 4
    rnd = np.random.default_rng(117).integers(0, count, (4096, count))
    denominator = size[rnd].sum(1)
    out = {}
    for key, v in values.items():
        ensure(len(v) == len(p) and np.isfinite(v).all(), "score")
        by = np.bincount(b, weights=v)
        pr = np.bincount(p, weights=v)
        live = np.bincount(p) > 0
        pr = pr[live]
        lo, hi = np.quantile(by[rnd].sum(1) / denominator, [0.025, 0.975])
        out[key] = dict(
            mean=float(np.mean(v)),
            lo=float(lo),
            hi=float(hi),
            blocks_positive=int((by > 0).sum()),
            products_positive=int((pr > 0).sum()),
            product_mean=float((pr / np.bincount(p)[live]).mean()),
            block_mean=float((by / size).mean()),
            stable=bool(
                enough
                and lo > 0
                and 2 * (by > 0).sum() > count
                and 2 * (pr > 0).sum() > len(pr)
                and by.sum() > max(by.max(), pr.max())
            ),
        )
    return dict(blocks=count, effective=eff, eligible=enough, stats=out)
