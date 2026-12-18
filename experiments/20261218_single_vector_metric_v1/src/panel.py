"""Closed training split only. Covariance and fixed arithmetic. No neural execution."""

import sys
import json
import hashlib
from pathlib import Path
import numpy as np
from .source import get


def bars(prices):
    p = 1e4 * np.log(prices)
    o, h, l, c = p.transpose(2, 0, 1)
    levels = p - p[:, 0:1, 0:1]
    r = np.diff(c, axis=1, prepend=o[:, :1])
    fields = np.stack((r, o - c, h - np.maximum(c, o), np.minimum(c, o) - l), -1)
    return levels, fields


def spectrum(m):
    cov = m.T @ m / len(m)
    mean = m.mean(0)
    cov -= np.outer(mean, mean)
    lam = np.linalg.eigvalsh(cov)[::-1]
    assert lam[-1] > -1.0e-8 * lam[0]
    lam = lam.clip(0)
    total = lam.sum()
    return dict(
        trace=float(total),
        tail={
            str(d): float(lam[d:].sum() / total)
            for d in [128, 384, 512, 768, 1024, 1280, 1536, 1792, 2048]
        },
        width={
            str(f): int(1 + np.searchsorted(lam.cumsum(), f * total))
            for f in (0.90, 0.95, 0.99)
        },
        rank=int((lam > 1.0e-10 * lam[0]).sum()),
    )


def cos(x, y):
    a, b = x.reshape(len(x), -1), y.reshape(len(y), -1)
    return np.sum(a * b, 1) / np.maximum(
        np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1.0e-15
    )


def fixed(f):
    # Disjoint 8-bar blocks. First return never refers to the hidden prior close.
    a = f.reshape(len(f), 64, 8, 4).copy()
    a[:, :, 0, 0] = -a[:, :, 0, 1]
    x, y = a[:, ::2], a[:, 1::2]

    def test(u, v):
        return cos(u, v) - cos(u, np.roll(v, 16, axis=1))

    def energy(u):
        power = np.sqrt((u[:, :, :, 0] ** 2).mean(2))
        return power - power.mean(1, keepdims=True)

    return np.stack([test(x, y), test(energy(x), energy(y))], 1)


def coverage(v, p, b):
    pts = (v > 0) + 0.5 * (v == 0)
    unique, bi, counts = np.unique(b, return_inverse=True, return_counts=True)
    totals = np.zeros((len(counts), v.shape[1]))
    np.add.at(totals, bi, pts)
    ids = np.random.default_rng(191).integers(len(counts), size=(10000, len(counts)))
    boot = totals[ids].sum(1) / counts[ids].sum(1, keepdims=True)
    return dict(
        windows=len(v),
        products=len(np.unique(p)),
        blocks=len(unique),
        effective=float(len(b) ** 2 / (counts @ counts)),
        accuracy=pts.mean(0).tolist(),
        interval=np.quantile(boot, [0.005, 0.995], axis=0).tolist(),
        product_mean=np.stack([pts[p == s].mean(0) for s in np.unique(p)])
        .mean(0)
        .tolist(),
    )


def run(folder):
    folder.mkdir(exist_ok=False, parents=True)
    a, items = get(512)
    ix, p, b = map(np.asarray, zip(*items))
    key = hashlib.sha256(ix.astype("<i8").tobytes()).hexdigest()
    assert key == "6c95cf2141118254e09845037ced5f39dd54fe7d854c09743749acd597274a8d"
    y = np.empty((len(ix), 2048))
    x = np.empty_like(y)
    for g in np.array_split(np.arange(len(ix)), 160):
        q = a["x"][ix[g, None] + np.arange(1, 513), :4]
        assert (q > 0).all() and np.isfinite(q).all()
        l, f = bars(q)
        y[g] = l.reshape(len(g), -1)
        x[g] = f.reshape(len(g), -1)
    margins = np.vstack([fixed(x[g]) for g in np.array_split(np.arange(len(ix)), 96)])
    out = dict(sha=key, support=coverage(margins, p, b))
    np.savez_compressed(folder / "margins.npz", blocks=b, products=p, margin=margins)
    for name, mat in (("levels", y), ("local", x)):
        out[name] = spectrum(mat)
        print(name, out[name])
    std = x.reshape(-1, 4).std(0)
    assert (std > 0).all()
    out["std_bp"] = std.tolist()
    x.reshape(-1, 4)[:] /= std
    out["equal_fields"] = spectrum(x)
    # The synthesis after inverting the learned map repeats one linear readout.
    # Estimate its stricter lower bound on all standardized chunks as well.
    vals = x.reshape(-1, 32)
    cov = vals.T @ vals / len(vals) - np.outer(vals.mean(0), vals.mean(0))
    ev = np.maximum(0.0, np.linalg.eigvalsh(cov))
    out["repeated24_equal_fields"] = float(ev[:8].sum() / ev.sum())
    out["by_product"] = {
        s: dict(
            count=int((p == s).sum()),
            accuracy=((margins[p == s] > 0) + 0.5 * (margins[p == s] == 0))
            .mean(0)
            .tolist(),
        )
        for s in np.unique(p)
    }
    (folder / "panel.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
