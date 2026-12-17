"""Only deterministic price arithmetic. No neural imports, no fitting."""

import numpy as np
from .market import ROOT, digest, panel
from .relative import relative
from pathlib import Path
import json
import sys


def pieces(x, length):
    # A cell has first and final quarters visible, central quarter held,
    # and an eighth on either side as an unused buffer.
    b = x.reshape(len(x), -1, length, 4)
    k = length // 4
    left = b[:, :, :k].copy()
    right = b[:, :, -k:].copy()
    center = b[:, :, 3 * k // 2 : 5 * k // 2].copy()
    for a in (left, right, center):
        a[:, :, 0, 0] = 0.0
    return np.concatenate([left, right], 2), center


def compare(x, y):
    n = x.shape[1]
    assert n % 2 == 0

    def contrast(a, b):
        return (a[:, : n // 2] - a[:, n // 2 :]) * (b[:, : n // 2] - b[:, n // 2 :])

    def scale(a):
        return np.arcsinh(abs(a[..., 1]) + a[..., 2] + a[..., 3]).mean(-1)

    dx = contrast(
        np.arcsinh(x[..., :2].sum(-1)).mean(-1), np.arcsinh(y[..., :2].sum(-1)).mean(-1)
    )
    amp = contrast(scale(x), scale(y))

    # Gaussian kernel between empirical distributions. Fixed width 1 asinh log-bp.
    def gram(a, b):
        aa = (a * a).sum(-1)[..., None]
        bb = (b * b).sum(-1)[..., None, :]
        dist = (aa + bb) - 2 * (a @ b.swapaxes(-1, -2))
        return np.exp(-0.5 * np.maximum(dist, 0)).mean((-2, -1))

    a, b = np.arcsinh(x), np.arcsinh(y)
    diff = gram(a, b) - gram(a, np.roll(b, n // 2, axis=1))
    k = diff[:, : n // 2] + diff[:, n // 2 :]
    return np.stack([dx, amp, k], axis=-1)


def calc(x, length):
    v, h = pieces(x, length)
    raw = compare(v, h)
    return (0.5 + 0.5 * np.sign(raw)).mean(1)


def stat(scores, blocks):
    bs, ix = np.unique(blocks, return_inverse=True)
    wt = np.bincount(ix)
    sums = np.array([np.bincount(ix, weights=v) for v in scores.T]).T
    take = np.random.default_rng(91765).integers(0, len(bs), size=(3000, len(bs)))
    vals = sums[take].sum(1) / wt[take].sum(1, keepdims=True)
    return dict(
        n=len(scores),
        blocks=len(bs),
        mean=scores.mean(0).tolist(),
        bounds=np.quantile(vals, [0.025, 0.975], axis=0).T.tolist(),
    )


def main(path):
    file = ROOT / "release.json"
    for name, value in json.loads(file.read_text())["files"].items():
        if digest(ROOT / name) != value:
            raise ValueError(name)
    bars, ix, rows = panel(path)
    # Different nonoverlapping window, exact product and all 512 clock minutes identical.
    groups = {}
    for j, entry in enumerate(rows):
        m = bars["m"][entry[2] + 1 : entry[2] + 513].astype("int64")
        assert (np.diff(m) > 0).all()
        key = (entry[0], int(m[0] % 1440), (m[1:] - m[0]).astype("<i4").tobytes())
        groups.setdefault(key, []).append(j)
    other = np.full(len(ix), -1, int)
    for ind in groups.values():
        if len(ind) > 1:
            ix2 = np.array(ind)
            other[ix2] = np.roll(ix2, len(ind) // 2)
    mask = other >= 0
    assert np.all(other[mask] != np.flatnonzero(mask))
    blocks = np.array([e[1] for e in rows])
    products = np.array([e[0] for e in rows])
    arrays = dict(blocks=blocks, products=products, source=ix, other=other)
    out = dict(
        release=digest(file),
        scope="train-only",
        products=len(set(products)),
        clock_pairs=int(mask.sum()),
        measures=["signed", "absolute", "kernel"],
        length={},
    )

    def load(idx):
        return relative(bars["x"][ix[idx, None] + np.arange(1, 513), :4])

    for length in [64, 128]:
        obs = []
        wrong = []
        for j in range(0, len(ix), 96):
            ids = np.arange(j, min(j + 96, len(ix)))
            x = load(ids)
            obs.append(calc(x, length))
            yes = ids[mask[ids]]
            if len(yes):
                v = pieces(load(other[yes]), length)[0]
                h = pieces(x[mask[ids]], length)[1]
                wrong.append((0.5 + 0.5 * np.sign(compare(v, h))).mean(1))
        w = np.concatenate(wrong)
        a = np.concatenate(obs)
        arrays["score" + str(length)] = a
        arrays["clock" + str(length)] = w
        # Clock swaps may cross date blocks. Point diagnostic only, no paired inference.
        out["length"][length] = dict(
            actual=stat(a, blocks),
            matched=a[mask].mean(0).tolist(),
            clock=w.mean(0).tolist(),
            by_product={
                i: a[products == i].mean(0).tolist() for i in sorted(set(products))
            },
        )
        print(
            length,
            out["length"][length]["actual"],
            out["length"][length]["matched"],
            out["length"][length]["clock"],
            flush=True,
        )
    base = ROOT / "runs/study"
    base.mkdir(exist_ok=False, parents=True)
    np.savez_compressed(base / "observed.npz", **arrays)
    out["sha256"] = digest(base / "observed.npz")
    (base / "results.json").write_text(
        json.dumps(out, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
