"""Closed-form calibration on stored vectors. No neural inference."""

import numpy as np
from .common import PLAN as P

TASKS = ("duration", "entries", "order")


def facts(p):
    # Convert to float64 or int64 before any addition.
    p = p.astype(np.float64)
    above = 2 * p > p.max(1, keepdims=True) + p.min(1, keepdims=True)
    idx = np.arange(1, p.shape[1] + 1)
    length = (idx - np.maximum.accumulate(idx * ~above, 1)).max(1)
    count = above[:, 0].astype("i8") + (above[:, 1:] & ~above[:, :-1]).sum(1)
    order = np.sign(p.argmin(1) - p.argmax(1))
    return np.stack([length, count, order], 1)


def questions(c, k):
    return np.stack([facts(c[:, a : a + int(k)]) for a in P["regions"][str(k)]], 1)


def byte_chart(c):
    # Local quote lattice derived without an external tick table. Preserve affine geometry.
    c = c.astype("i8")
    grid = np.maximum(np.gcd.reduce(abs(np.diff(c, axis=1)), axis=1), 1)
    offset = (c - c.min(1, keepdims=True)) // grid[:, None]
    scale = np.maximum((offset.max(1) + 254) // 255, 1)[:, None]
    out = (offset + scale // 2) // scale
    if out.max() > 255:
        raise ArithmeticError()
    return out.astype("u1"), scale[:, 0] == 1


def pairmean(c):
    centered = c.astype(float) - c.mean(1, keepdims=True)
    y = centered / np.maximum(centered.std(1, keepdims=True), 1e-12)
    return y.reshape(len(c), 256, 2).mean(-1).astype("f2")


def ridge(x, y, t):
    x = x.astype(float)
    t = t.astype(float)
    mu = x.mean(0)
    scale = x.std(0, ddof=1)
    scale[scale < 1e-7] = 1
    z = (x - mu) / scale
    yy = y.reshape(len(y), -1)
    m = yy.mean(0)
    w = np.linalg.solve(
        z.T @ z + P["ridge"] * len(x) * np.eye(x.shape[1]), z.T @ (yy - m)
    )
    return (((t - mu) / scale) @ w + m).reshape((len(t), *y.shape[1:]))


def signed(y, x):
    return float(
        np.mean([(0.5 + 0.5 * s * np.sign(x[y * s > 0])).mean() for s in (-1, 1)])
    )


def assess(y, x):
    if not np.isfinite(x).all():
        raise ValueError("invalid readout")
    # Oldest and latest crops of each parent. Count true ties separately.
    delta = y[:, 0] - y[:, -1]
    guess = x[:, 0] - x[:, -1]
    out = {}
    for j, key in enumerate(TASKS):
        a, b = y[:, :, j], x[:, :, j]
        if j < 2:
            scores = np.abs(a - b).mean(0)
            row = dict(
                mae=float(scores.mean()),
                by_region=scores.tolist(),
                oldest_latest=signed(delta[:, j], guess[:, j]),
                support=[int((np.sign(delta[:, j]) == k).sum()) for k in (-1, 0, 1)],
                exact_fraction=float((a == b).mean()),
            )
        else:
            scores = [signed(i, h) for i, h in zip(a.T, b.T, strict=True)]
            row = dict(balanced=float(np.mean(scores)), by_region=scores)
        out[key] = row
    return out


def block_checks(y, x, base, blocks):
    keys, idx = np.unique(blocks, return_inverse=True)
    m = len(keys)
    draws = np.random.default_rng(1616712).multinomial(m, [1 / m] * m, size=P["draws"])

    def bins(a):
        return np.bincount(idx, weights=a, minlength=m)

    def report(col):
        truth = y[:, 0, col] - y[:, -1, col]

        def margin(t):
            return np.sign(t[:, 0, col] - t[:, -1, col])

        a = margin(x)
        b = margin(base)
        pieces = []
        for s in (1, -1):
            keep = truth * s > 0
            den = draws @ bins(keep)
            if np.any(den == 0):
                raise ValueError("support")
            pieces.append((draws @ bins(keep * s * (a - b) * 0.5)) / den)
        xa = bins(abs(x[:, :, col] - y[:, :, col]).mean(1))
        xb = bins(abs(base[:, :, col] - y[:, :, col]).mean(1))
        return dict(
            pair_ci=np.quantile(np.mean(pieces, 0), [0.025, 0.975]).tolist(),
            mae_improvement=float(1 - xa.sum() / xb.sum()),
            mae_gain_ci=np.quantile(
                1 - (draws @ xa) / (draws @ xb), [0.025, 0.975]
            ).tolist(),
            blocks=m,
            better_mae_blocks=int((xa < xb).sum()),
        )

    return {k: report(i) for i, k in enumerate(TASKS[:2])}


def compare(train, test, train_banks, test_banks, blocks, active, refs, chart=None):
    results = {}
    for width in P["regions"]:
        cal = questions(train, width)
        truth = questions(test, width)
        estimates = {
            name: ridge(x, cal, test_banks[name]) for name, x in train_banks.items()
        }
        estimates["mismatched"] = np.roll(estimates[active], len(truth) // 2, 0)
        estimates["constant"] = np.broadcast_to(np.median(cal, axis=0), truth.shape)
        if chart is not None:
            estimates["byte_direct"] = questions(chart, width)
        scores = {k: assess(truth, z) for k, z in estimates.items()}
        pairs = (
            {
                k: block_checks(truth, estimates[active], estimates[k], blocks)
                for k in refs
            }
            if width == "97"
            else {}
        )
        results[width] = dict(scores=scores, versus=pairs)
    return results
