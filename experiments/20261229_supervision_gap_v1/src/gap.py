"""Arithmetic isolation of objective agreement, trend agreement and conditional residuals."""

import json
import sys
from pathlib import Path
import numpy as np
from checks import ROOT, seal
from order import arms, crossed, fact, score
from panels import windows


def corr(x, y):
    def norm(z):
        v = z - z.mean(axis=-1, keepdims=True)
        return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-7)

    return (norm(x) * norm(y)).sum(-1).mean()


def remove(z, g):
    v = z.copy()
    for label in np.unique(g):
        keep = g == label
        v[keep] -= v[keep].mean(0)
    return v


def interaction(z, g, h):
    return remove(remove(z, g).T, h).T


def notes(f, i, j, predictions):
    # Unmatched, unfiltered groups of 32 references. Full-bank calculation below is
    # descriptive and never feeds back into a score or an optimization.
    a, b = i.reshape(-1), j.reshape(-1)
    r = f["ramp"]
    old, new = [
        (f[k][a].transpose(1, 0, 2) @ f[k][b].transpose(1, 2, 0)).prod(0)
        for k in ("old", "nested")
    ]
    t = r[a, None] * r[None, b]
    q = np.sign(t)

    def zero(v):
        return v - v.mean(1, keepdims=True)

    def blocks(v):
        m = v.reshape(len(i), 32, len(j), 32)
        return m[np.arange(len(i)), :, np.arange(len(j)), :]

    s = interaction(new, np.sign(r[a]), np.sign(r[b]))
    data = dict(
        trend_sign=corr(blocks(q), blocks(new)),
        trend=corr(blocks(t), blocks(new)),
        old=corr(blocks(old), blocks(new)),
        full_trend=corr(t, new),
        full_sign=corr(q, new),
        residual_energy=(s * s).sum() / np.square(zero(new)).sum(),
        signal_rms=np.sqrt((s * s).mean()),
    )
    for key, z in predictions.items():
        p = z[0][a] @ z[1][b].T
        u = interaction(p, np.sign(r[a]), np.sign(r[b]))
        data[key] = dict(
            batch=corr(blocks(p), blocks(new)),
            all=corr(p, new),
            residual=corr(u, s),
            to_sign=corr(p, q),
        )

        # Same examples and reference pool, group-level cyclic change of candidate panels.
        def rolled(x):
            v = x.reshape(len(i), 32, len(j), 32)
            return v[
                np.arange(len(i)), :, (np.arange(len(j)) + len(j) // 2) % len(j), :
            ]

        data[key]["recombined"] = corr(rolled(p), rolled(new))
    return data


def split_code(f, code, y, seed, cal):
    pairs = crossed(code, y, seed, cal)
    a, b, c, d = pairs.T
    assert (
        (np.sign(f["ramp"][a]) == np.sign(f["ramp"][b]))
        & (np.sign(f["ramp"][c]) == np.sign(f["ramp"][d]))
    ).all()
    sums = {}
    for sign, i, j in ((1, a, c), (-1, b, c), (-1, a, d), (1, b, d)):
        for k, v in score(f, i, j).items():
            sums[k] = sums.get(k, 0) + sign * v
    out = {
        k: float(np.mean(0.5 + 0.5 * np.sign(y[a] * y[c] * s))) for k, s in sums.items()
    }
    assert out["net"] == out["quarter"] == 0.5
    return dict(pairs=len(pairs), paired=out)


def run(path):
    res = dict(release=seal())
    _, panels = windows(path)
    for h, (name, pan) in enumerate(zip(["early", "late"], panels, strict=True)):
        res[name] = {}
        x = pan["log"]
        for n in [64, 128, 512, 96, 192, 384]:
            f, code = arms(x, n)
            order = (
                np.random.default_rng(299850 + h)
                .permutation(len(x))[: len(x) // 1024 * 1024]
                .reshape(-1, 2, 16, 32)
            )
            vals = [notes(f, i, j, {}) for i, j in order]
            record = dict(
                panels=len(vals),
                used=int(order.size),
                avg={k: np.mean([v[k] for v in vals]) for k in vals[0]},
                detail=vals,
            )
            if n in [96, 192, 384]:
                record.update(
                    split_code(
                        f, code, fact(x, n), 28900 + 1000 * h + n, pan["calendar"]
                    )
                )
            res[name][n] = record
    with (ROOT / "runs/market.json").open("x") as file:
        json.dump(res, file, indent=2, allow_nan=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
