"""Address-first transfer probes. No truth-based candidate selection or model updates."""

import numpy as np

from .identity import CFG
from .writer import ridge


def crossings(q, n):
    bars = q[:, -n:].reshape(len(q), 16, -1, 4)
    a = bars[:, :8, :, 1].max(2)[:, :, None]
    high = bars[:, 8:, :, 1].max(2)[:, None, :]
    low = bars[:, 8:, :, 2].min(2)[:, None, :]
    return ((a < high) & (a > low)).astype(float) - ((a > high) | (a < low)).astype(
        float
    )


def board_counts(t, p):
    yes, no = t > 0, t < 0

    # For pair of early rows i,j count columns i+,j- and i-,j+.
    # Columns with a tie are never credited. Count both orientations once overall.
    def opposite(a, b):
        return a.astype(np.int64) @ b.swapaxes(1, 2).astype(np.int64)

    def count(m):
        return (m * m.swapaxes(1, 2)).sum((1, 2)) / 2

    u = opposite(yes, no)
    v = opposite(yes & (p > 0), no & (p < 0))
    pos = opposite(yes & (p > 0), no)
    neg = opposite(yes, no & (p < 0))
    den = count(u)

    def rate(m):
        return (m * u.swapaxes(1, 2)).sum((1, 2)) / (2 * den).clip(1)

    out = np.stack([den > 0, count(v) / den.clip(1), rate(pos), rate(neg)], 1)
    assert ((out >= 0) & (out <= 1)).all()
    return out


def masks(w):
    q = w.price
    c = q[:, :, 3]
    earlier = q[:, -128:-32]
    top = earlier[:, :, 1].max(1)
    low = earlier[:, :, 2].min(1)
    width = top - low
    test = q[:, -32:, 1] >= top[:, None]
    peak = c.argmax(1)
    valley = c.argmin(1)
    spread = q[:, -512:, 1].max(1) - q[:, -512:, 2].min(1)
    return dict(
        seen=~w.held,
        held=w.held,
        reversal=(c[:, 255] - c[:, 0]) * (c[:, -1] - c[:, 255]) < 0,
        up_high_first=(c[:, -1] > c[:, 0]) & (peak < valley),
        up_low_first=(c[:, -1] > c[:, 0]) & (peak > valley),
        down_high_first=(c[:, -1] < c[:, 0]) & (peak < valley),
        down_low_first=(c[:, -1] < c[:, 0]) & (peak > valley),
        breakout=(width < 0.4 * spread) & ((c[:, -1] > top) | (c[:, -1] < low)),
        repeated=(test[:, 1:] & ~test[:, :-1]).sum(1) >= 2,
    )


def support(w):
    # Count eligible boards before inference, never feed the mask to the reader.
    out = {}
    for name, m in masks(w).items():
        if name not in ("seen", "held"):
            continue
        q = w.price[m]
        for n in CFG["transfer_spans"]:
            a = crossings(q, n)
            ok = board_counts(a, a)[:, 0] > 0
            _, b = np.unique(w.blocks[m][ok], return_counts=True)
            eff = float(b.sum() ** 2 / max(1, b @ b))
            prod = len(np.unique(w.product[m][ok]))
            out[f"{name}-{n}"] = dict(
                n=len(q), boards=int(ok.sum()), products=prod, effective=eff
            )
            if ok.sum() < 200 or eff < 16 or prod < 5:
                raise ValueError(out)
    return out


def read_fit(x, y):
    mu = x.double().mean(0)
    mean = y.double().mean(0)
    w, info = ridge(x.double() - mu, y.double() - mean)
    return (mu, w, mean), info


def answer(x, fit):
    mu, w, mean = fit
    return (x.double() - mu) @ w + mean


def labels(q):
    return np.stack([crossings(q, n) for n in CFG["transfer_spans"]], 1).astype(np.int8)


def endpoints(q):
    out = []
    for n in CFG["transfer_spans"]:
        v = q[:, -n:].reshape(len(q), 16, -1, 4)
        out.append(
            np.concatenate(
                [v[:, :8, :, 1].max(2), v[:, 8:, :, 2].min(2), v[:, 8:, :, 1].max(2)], 1
            )
        )
    return np.stack(out, 1)


def compose(y):
    a, low, high = np.split(y, 3, -1)
    return np.minimum(
        a[..., None] - low[..., None, :], high[..., None, :] - a[..., None]
    )


def margins(q):
    return compose(endpoints(q))


def questions(w):
    from .data import quotes

    # Labels use raw quote precision including ties. Regression targets are in chart units.
    t = labels(w.price)
    assert np.array_equal(t, np.sign(margins(w.price)))
    parts = endpoints(quotes(w)[0].numpy())
    assert np.array_equal(t, np.sign(compose(parts)))
    return t, parts.reshape(len(t), -1)


NAMES = ("balanced", "four", "hard_positive", "hard_negative", "ordering", "separable")


class Boards:
    """All strict checkerboards. Each rectangle counted once, either orientation."""

    def __init__(self, t):
        self.t = t.reshape(-1, 64)
        self.n = len(self.t)
        u, v = np.triu_indices(8, 1)
        i, k = np.repeat(u, 28), np.repeat(v, 28)
        j, col = np.tile(u, 28), np.tile(v, 28)
        ids = np.stack([8 * i + j, 8 * k + col, 8 * i + col, 8 * k + j], 1)
        cases = []
        for first in range(0, self.n, 1024):
            s = self.t[first : first + 1024]
            a, b, c, d = (s[:, p] for p in ids.T)
            r, m = np.nonzero((a == b) & (c == d) & (a * c < 0))
            # Save absolute cell indices, putting the two positive cells first.
            pick = np.where((a[r, m] > 0)[:, None], ids[m], ids[m][:, [2, 3, 0, 1]])
            cases.append((r + first)[:, None] * 64 + pick)
        self.idx = np.concatenate(cases)
        self.row = self.idx[:, 0] // 64
        self.count = np.bincount(self.row, minlength=self.n)

    def stats(self, score):
        p = np.asarray(score).reshape(self.n, 64)
        if not np.isfinite(p).all():
            raise FloatingPointError("invalid answers")
        a, b, c, d = p.ravel()[self.idx].astype(np.float64).T
        m = a + b - (c + d)

        def mean(y):
            return np.bincount(self.row, weights=y, minlength=self.n) / self.count.clip(
                1
            )

        t = self.t
        return np.stack(
            [
                (t > 0).sum(1),
                (t < 0).sum(1),
                ((p > 0) & (t > 0)).sum(1),
                ((p < 0) & (t < 0)).sum(1),
                self.count > 0,
                mean((a > 0) & (b > 0) & (c < 0) & (d < 0)),
                mean(0.5 * (a > 0) + 0.5 * (b > 0)),
                mean(0.5 * (c < 0) + 0.5 * (d < 0)),
                mean((m > 0) + 0.5 * (m == 0)),
                mean(np.minimum(a, b) > np.maximum(c, d)),
            ],
            1,
        ).reshape(-1, 3, 10)


def measure(totals):
    yes, no, right, reject, available = np.moveaxis(totals[..., :5], -1, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.concatenate(
            [
                (0.5 * (right / yes + reject / no))[..., None],
                totals[..., 5:] / available[..., None],
            ],
            -1,
        )


def summary(rows, detail=False):
    totals = rows.sum(0)
    rates = measure(totals)

    def convert(r):
        return {
            k: float(v) if np.isfinite(v) else None
            for k, v in zip(NAMES, r, strict=True)
        }

    out = dict(
        n=len(rows),
        eligible=totals[:, 4].astype(int).tolist(),
        **convert(rates.mean(0)),
    )
    if detail:
        out["spans"] = {
            str(n): dict(
                **convert(rates[i]),
                yes=int(totals[i, 0]),
                no=int(totals[i, 1]),
                ties=int(64 * len(rows) - totals[i, :2].sum()),
            )
            for i, n in enumerate(CFG["transfer_spans"])
        }
    return out


def paired(x, y, groups):
    ids, g = np.unique(groups, return_inverse=True)
    agg = np.zeros((len(ids), 2, 3, 10))
    np.add.at(agg, g, np.stack([x, y], axis=1))
    weights = np.random.default_rng(51717).multinomial(
        len(ids), np.full(len(ids), 1 / len(ids)), CFG["bootstrap"]
    )
    totals = (weights @ agg.reshape(len(ids), -1)).reshape(-1, 2, 3, 10)
    vals = measure(totals).mean(2)
    d = vals[:, 0] - vals[:, 1]
    if not np.isfinite(d).all():
        return dict(groups=len(ids), supported=False)
    return dict(
        groups=len(ids),
        supported=True,
        ci95=np.quantile(d, [0.025, 0.975], axis=0).T.tolist(),
    )


def decide(rows, w):
    out = {}
    for k, m in [("seen", ~w.held), ("held", w.held)]:
        x = rows["trained-min"][m]
        vs = {}
        for key in ["trained-mean", "trained-ridge"] + [
            nm + "-min" for nm in CFG["representations"] if nm != "trained"
        ]:
            y = rows[key][m]
            delta = measure(x.sum(0)).mean(0) - measure(y.sum(0)).mean(0)
            grp = [paired(x, y, g[m]) for g in (w.product, w.blocks)]
            supported = all(z["supported"] for z in grp)
            lower = (
                np.min([np.array(z["ci95"])[:, 0] for z in grp], 0)
                if supported
                else np.full(6, -np.inf)
            )
            protected = key != "trained-mean" or min(delta[[0, 2, 3]]) >= -0.02
            vs[key] = dict(
                delta=delta.tolist(),
                product=grp[0],
                time=grp[1],
                supported=supported,
                read_ok=bool(delta[1] >= 0.05 and lower[1] > 0 and protected),
                representation_ok=bool((delta[:4] > 0).all() and (lower[:4] > 0).all()),
            )
        out[k] = dict(
            vs=vs,
            read=all(vs[a]["read_ok"] for a in ("trained-mean", "trained-ridge")),
            representation=all(
                vs[a + "-min"]["representation_ok"]
                for a in ("original", "fixed", "shuffled", "raw", "raw_trained")
            ),
        )
    return out
