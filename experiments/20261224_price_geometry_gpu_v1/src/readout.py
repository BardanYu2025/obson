"""Frozen linear calibration. The model never sees the order targets."""

import numpy as np
from .identity import CFG
from .questions import first_hit


def labels(q):
    return first_hit(np.rint(q * 10000).astype(np.int64))


def correct(scores, cells):
    return (cells >= 0) & (scores * np.where(cells % 2 == 1, 1, -1) > 0)


def summary(hit, cells):
    n = np.bincount(cells[cells >= 0], minlength=4)
    h = np.bincount(cells[hit & (cells >= 0)], minlength=4)
    v = h / np.maximum(1, n)
    return dict(
        n=n.tolist(),
        hits=h.tolist(),
        equal=float(v.mean()) if n.min() > 0 else None,
        natural=float(h.sum() / n.sum()) if n.sum() else None,
        excluded=int((cells < 0).sum()),
    )


class Ridge:
    def __init__(self, x, cells, extra=False):
        take = cells >= 0
        c = cells[take]
        cnt = np.bincount(c, minlength=4)
        if cnt.min() == 0:
            raise ValueError("empty calibration stratum")
        w = len(c) / (4.0 * cnt[c])
        u = w / len(c)
        x = x[take].astype(float)
        self.center = u @ x
        self.train = x - self.center
        self.scale = float(np.sum(self.train**2) / len(c))
        if not np.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("constant features")
        y = np.where(c % 2 == 1, 1.0, -1.0)
        kernel = (self.train @ self.train.T) / self.scale

        def solve(k, lam):
            return np.linalg.solve(k + np.diag(lam / w), y)

        self.weight = np.stack(
            [
                self.train.T @ solve(kernel, lam) / self.scale
                for lam in ([0.001, 0.0001, 0.01] if extra else [0.001])
            ],
            1,
        )
        self.extra = extra
        if extra:
            k = kernel + kernel**2
            self.mu = k @ u
            self.u = u
            self.const = float(u @ self.mu)
            self.beta = solve(k - self.mu[:, None] - self.mu[None] + self.const, 0.001)
        else:
            self.train = None

    def score(self, x, extra=False):
        v = x.astype(float) - self.center
        z = v @ self.weight
        out = {"linear": z[:, 0]}
        if extra and self.extra:
            k = v @ self.train.T / self.scale
            k = k + k**2
            out.update(
                weak=z[:, 1],
                strong=z[:, 2],
                quadratic=(k - (k @ self.u)[:, None] - self.mu[None] + self.const)
                @ self.beta,
            )
        if not all(np.isfinite(x).all() for x in out.values()):
            raise FloatingPointError("probe")
        return out


def train_pca(data):
    panel = data.full["train", 1]
    arr, _ = data.arrays(
        [panel[i] for i in np.linspace(0, len(panel) - 1, 2048, dtype=int)]
    )
    x = raw(arr)
    mean = x.mean(0)
    x -= mean
    _, v = np.linalg.eigh(x.T @ x)
    return mean, v[:, -128:]


def raw(q):
    return (1e4 * np.log(q / q[:, :1, :1])).reshape(len(q), -1)


def controls(q, pca):
    x = raw(q)
    mean, basis = pca
    return dict(raw=x, tail=x[:, -32:], ends=x[:, [0, 1023]], pca=(x - mean) @ basis)


def oof(features, cells, blocks):
    out = {}
    for name, x in features.items():
        s = np.empty(len(x))
        for b in np.unique(blocks):
            v = blocks == b
            s[v] = Ridge(x[~v], cells[~v]).score(x[v])["linear"]
        out[name] = summary(correct(s, cells), cells)
    return out


def lower_bounds(hits, cells, blocks, groups=4):
    # Block counts are pooled before giving equal weight to each stratum.
    valid = cells >= 0
    b, idx = np.unique(blocks[valid], return_inverse=True)
    n = len(b)
    if n < 2:
        raise ValueError("missing blocks")
    packed = idx * groups + cells[valid]

    def hist(v):
        return np.bincount(packed, weights=v, minlength=n * groups).reshape(n, groups)

    den = hist(np.ones(len(idx)))
    draw = np.random.default_rng(CFG["bootstrap_seed"]).integers(
        n, size=(CFG["draws"], n)
    )
    total = den[draw].sum(1)
    if total.min() == 0:
        return None
    out = {}
    for name, h in hits.items():
        if name == "learned":
            continue
        gain = hist(hits["learned"][valid].astype(float) - h[valid].astype(float))
        dif = (gain[draw].sum(1) / total).mean(1)
        out[name] = np.quantile(dif, [0.025, 0.975]).tolist()
    return out


def stratified(q, cells, hits, rows, unique):
    price = np.log(q[:, :256, 3])
    slices = {"unique": unique}
    for label, val in [
        ("net", price[:, -1] - np.log(q[:, 0, 0])),
        ("vol", np.std(np.diff(price, axis=1), axis=1)),
    ]:
        # Predetermined within-panel quartiles for descriptions only.
        ix = np.searchsorted(np.quantile(val, [0.25, 0.5, 0.75]), val)
        for i in range(4):
            slices[label + str(i)] = ix == i
    out = {
        key: {a: summary(h[sel], cells[sel]) for a, h in hits.items()}
        for key, sel in slices.items()
    }
    for key, j in [("product", 0), ("contract", 1)]:
        ids = np.array([r[j] for r in rows])
        _, ix = np.unique(ids, return_inverse=True)
        out[key] = {}
        for name, h in hits.items():
            rates = []
            for g in range(4):
                keep = cells == g
                den = np.bincount(ix[keep])
                num = np.bincount(ix[keep], weights=h[keep])
                use = den > 0
                rates.append(float((num[use] / den[use]).mean()) if use.any() else None)
            out[key][name] = dict(
                cells=rates, equal=float(np.mean(rates)) if None not in rates else None
            )
    return out


def four(q, tick):
    # No control tags or unmodified prices are given to the probe.
    hi = q[:, :256, 1].max(1)
    lo = q[:, :256, 2].min(1)
    mid = (hi + lo) / 2
    assert np.all((lo > 2 * tick) & (tick > 0))

    def candle(h, low):
        return np.stack([mid, h, low, mid], 1)

    wide = candle(hi + tick, lo - tick)
    small = candle(mid, mid)
    up = candle(hi + 2 * tick, mid)
    down = candle(mid, lo - 2 * tick)
    vals = [
        (wide, down, small),
        (small, down, wide),
        (wide, up, small),
        (small, up, wide),
    ]
    v = q[:, None].repeat(4, axis=1)
    for j, group in enumerate(vals):
        v[:, j, [48, 120, 206]] = np.stack(group, axis=1)
    return v.reshape(-1, 512, 4)
