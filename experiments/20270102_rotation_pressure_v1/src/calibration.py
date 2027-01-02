"""Early-only spectrum scan. Per-length price maps and one common writer."""

import numpy as np
from base import ensure, digest
from windows import addresses
from samples import streams, local
from transport import unit, rotate_inputs, fit, predict, ratio, ceiling, residual

TIMES = (
    np.array([0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 8.0])
    * np.pi
    / 96
)
DENSE = np.sort(np.r_[TIMES, ((np.arange(117) + 0.4) / 117) * TIMES[-1]])
PHASES = (0.0, 0.03125, -0.03125, 0.125, -0.125, 0.5, -0.5, 2.0, -2.0, 8.0, -8.0)
CARRIES = (0.0, 1.0, 8.0, 64.0)
SIZES = (64, 96)


def bridge(c):
    return c[:, :-1] - c[:, [-1]] * (np.arange(1, c.shape[1]) / c.shape[1])


def raw_ids(n):
    return np.rint(np.arange(1, 7) * n / 7).astype(int)


def raw_reads(c):
    n = c.shape[1]
    return c[:, np.r_[n, raw_ids(n)] - 1]


def fixed_reads(x):
    d = x[:, :, 0]
    return np.column_stack(
        [d.sum(1), x[:, :, 3].sum(1) + d @ (d.shape[1] - 1 - 2 * np.arange(d.shape[1]))]
    )


def gather(rows, n):
    ix, products = addresses(rows, n)
    slots = np.random.default_rng(252).integers(0, 2, len(rows))
    which = SIZES.index(n)
    ix = ix[slots[ix[:, 0]] == which]
    names = sorted(set(r[0] for r in rows))
    products = [names[k] for k in np.unique(ix[:, 3])]
    x = np.concatenate([local(f, m, n) for p, f, m in streams(rows, ix, n)])
    ensure((x[:, :, 1] == 0).all(), "unexpected nonzero gap, needs a new control")
    y = bridge(x[:, :, 0].cumsum(1))
    return (
        x,
        y,
        dict(
            n=len(ix),
            addresses=digest(ix.tolist()),
            products=products,
            last=int(ix[:, 2].max()),
            ceiling=ceiling(y, x[:, :, 0].sum(1, keepdims=True)),
        ),
    )


def scan(x, y, scale):
    """Compute all candidate scores by small covariance matrices, not per-choice training."""
    d, _, r, w = x.transpose(2, 0, 1)
    c = d.cumsum(1)
    times = np.arange(1, d.shape[1] + 1)
    a = np.column_stack([np.ones(len(x)), c[:, -1]])
    y0 = residual(y, c[:, [-1]])
    denom = (y0 * y0).sum()
    s = {}
    for p in PHASES:
        freq = DENSE if p == 0 else TIMES
        t = unit(np.outer(times, freq))
        carrier = unit(p * c / scale)
        v = (carrier * (r + 1j * w)) @ t
        u = (carrier * (1j * d)) @ t
        for k in CARRIES:
            vals = v + k * u
            vals = vals - a @ np.linalg.lstsq(a, vals, rcond=None)[0]
            real = np.stack([vals.real, vals.imag], axis=-1).transpose(1, 0, 2)
            gram = real.transpose(0, 2, 1) @ real
            cross = real.transpose(0, 2, 1) @ y0
            model = np.linalg.pinv(gram, rcond=1.0e-13) @ cross
            score = (model * cross).sum((1, 2)) / denom
            for f, z in zip(freq, score):
                s[(float(f), float(p / scale), k)] = float(z)
    return s


def calibrate(rows):
    early = {n: gather(rows, n) for n in SIZES}
    scale = np.sqrt(
        np.mean(
            [np.mean(x[:, :, 0].cumsum(1)[:, -1] ** 2) for x, _, _ in early.values()]
        )
    )
    ensure(float(scale) > 0, "price scale")
    scores = {n: scan(x, y, scale) for n, (x, y, _) in early.items()}
    all_scores = {
        q: float(np.mean([s[q] for s in scores.values()])) for q in scores[64]
    }

    def best(test):
        return max((q for q in all_scores if test(*q)), key=all_scores.get)

    qs = {
        "free": best(lambda a, b, k: True),
        "both": best(lambda a, b, k: b != 0),
        "time": best(lambda a, b, k: b == 0),
        "original": best(lambda a, b, k: k == 0 and b != 0),
        "original_time": best(lambda a, b, k: k == 0 and b == 0),
    }
    a, b, k = qs["both"]
    qs["zero"] = (a, 0.0, k)
    qs["opposite"] = (a, -b, k)
    heads = {}
    info = {}
    for n, (x, y, m) in early.items():
        c = x[:, :, 0].cumsum(1)
        base = {"raw2": raw_reads(c), "raw6": raw_reads(c), "fixed": fixed_reads(x)}
        base.update({key: rotate_inputs(x, q) for key, q in qs.items()})
        maps = {key: fit(v, y, None if key == "raw6" else 2) for key, v in base.items()}
        values = {key: ratio(y, v, predict(v, maps[key])) for key, v in base.items()}
        for key, q in qs.items():
            ensure(
                abs(values[key] - scores[n][q]) < 1.0e-8
                and values[key] < m["ceiling"] + 1.0e-8,
                "spectrum",
            )
        info[str(n)] = dict(
            **m, values=values, heads={key: mat.tolist() for key, mat in maps.items()}
        )
        heads[n] = maps
    return (
        qs,
        heads,
        dict(
            data=info,
            scale=float(scale),
            choices=qs,
            grid=[
                list(q) + [scores[64][q], scores[96][q], v]
                for q, v in all_scores.items()
            ],
        ),
    )
