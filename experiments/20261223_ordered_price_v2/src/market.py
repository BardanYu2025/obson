"""Within-training arithmetic only. No fitting and no torch imports."""

import os
from pathlib import Path
import numpy as np
from .identity import ROOT, sha, read, verify, emit, CFG


def addresses():
    folder = Path(os.environ["BABEL_CACHE"])
    source = read(ROOT / "configs/binding.json")
    for name, h in source["cache"].items():
        if sha(folder / name) != h:
            raise ValueError(name)
    cat = read(folder / "catalog.json")
    assert (cat["inputs"], cat["design"]) == (
        source["inputs_hash"],
        source["design_hash"],
    )
    bars = np.memmap(
        folder / "bars.bin", mode="r", dtype=[("m", "<i4"), ("x", "<f8", 7)]
    )
    windows = [
        (p, j)
        for p, contract, period, split, start, count in cat["runs"]
        if period == 1 and split == "train"
        for j in range(start, start + count - 511, 512)
    ]
    assert len(windows) == CFG["windows"] == len({j for _, j in windows})
    return bars, windows


def risks(x):
    # Float64 only. Shape B,65,4. No learning or fitting.
    assert x.shape[1:] == (65, 4)
    assert (x > 0).all() and np.isfinite(x).all()
    assert (x[:, :, 1] >= x[:, :, [0, 3]].max(-1)).all() and (
        x[:, :, 2] <= x[:, :, [0, 3]].min(-1)
    ).all()
    spread = np.log(x[:, :, 1] / x[:, :, 2]) * 10000
    c = 10000 * np.log(x[:, :, 3])
    d = np.arange(2, 32)
    side = spread[:, 32 + np.array([-1, 1])[:, None] * d]
    a, b, e = (s.mean(-1) for s in (side[:, :, :6], side[:, :, 6:18], side[:, :, 18:]))
    blend = (b + e) / 2
    masks = {
        "local": a,
        "symmetric": (a + blend) / 2,
        "inner": (a + b) / 2,
        "reverse": (a + e) / 2,
    }
    out = {}
    for tag, m in masks.items():
        # Close interpolated in log price. More activity on left raises weight of right anchor.
        den = m.sum(-1)
        w = np.divide(m[:, 0], den, out=np.full_like(den, 0.5), where=den > 0)
        out["close_" + tag] = c[:, 30] + w * (c[:, 34] - c[:, 30])
        out["span_" + tag] = m.mean(1)
    out["close_half"] = (c[:, 30] + c[:, 34]) * 0.5
    return out, dict(close=c[:, 32], span=spread[:, 32])


def collect(bars, windows):
    names = sorted({p for p, _ in windows})
    pid = {p: i for i, p in enumerate(names)}
    result = []
    for k in range(0, len(windows), 128):
        part = windows[k : k + 128]
        idx = np.array([j for _, j in part])[:, None] + np.arange(512)
        t = bars["m"][idx]
        assert (np.diff(t, axis=1) > 0).all() and (
            t < np.datetime64("2022-10-01", "m").astype(int)
        ).all()
        offsets = np.arange(0, 512 - 64, 72)
        r, j = np.nonzero((t[:, offsets + 64] - t[:, offsets]) == 64)
        pos = idx[r, offsets[j]]
        x = bars["x"][pos[:, None] + np.arange(65), :4]
        q = (
            bars["m"][pos + 32]
            .astype("datetime64[m]")
            .astype("datetime64[M]")
            .astype(int)
            // 3
        )
        product = np.array([pid[p] for p, _ in part])[r]
        estimates, actual = risks(x)
        errors = {
            tag: (pred - actual[tag.split("_")[0]]) ** 2
            for tag, pred in estimates.items()
        }
        result.append(np.column_stack([product, q, *errors.values()]))
    values = np.concatenate(result)
    return values[:, :2].astype(int), dict(zip(errors, values[:, 2:].T)), names


def check(idx, err):
    p, q = idx.T

    def means(x, key):
        ids, a = np.unique(key, return_inverse=True)
        return dict(zip(map(str, ids), np.bincount(a, weights=x) / np.bincount(a)))

    def compare(x, y):
        # Improvement using inner instead of y. Complete calendar quarters jointly resampled.
        a, b = err[x], err[y]
        quarter = means(b - a, q)
        product = means(b - a, p)
        rng = np.random.default_rng(20261223)
        _, inv = np.unique(q, return_inverse=True)
        sample = rng.integers(len(quarter), size=(3000, len(quarter)))

        def agg(v):
            return np.bincount(inv, weights=v)[sample].sum(1)

        score = (b.mean() - a.mean()) / b.mean()
        lo, hi = np.quantile(1 - agg(a) / agg(b), [0.025, 0.975])
        same = int(sum(v > 0 for v in quarter.values()))
        return dict(
            fraction=score,
            paired_quarter_band=[lo, hi],
            positive_quarters=same,
            effect_by_quarter=quarter,
            effect_by_product=product,
            qualifies=bool(
                len(q) >= 50000
                and len(quarter) >= 20
                and len(product) >= 25
                and score >= 0.01
                and lo > 0
                and 3 * same >= 2 * len(quarter)
                and min(
                    np.mean(list(quarter.values())), np.mean(list(product.values()))
                )
                > 0
            ),
        )

    comparisons = {}
    for label in ["span", "close"]:
        comparisons[label] = {
            other: compare(label + "_inner", label + "_" + other)
            for other in (
                ["reverse", "symmetric", "local"]
                + (["half"] if label == "close" else [])
            )
        }
    return comparisons


def main():
    commit = verify()
    bars, w = addresses()
    keys, err, names = collect(bars, w)
    results = check(keys, err)
    signal = {
        label: all(s["qualifies"] for s in seq.values())
        for label, seq in results.items()
    }
    emit(
        "market.json",
        dict(
            commit=commit,
            windows=len(w),
            addresses=7 * len(w),
            usable=len(keys),
            products=names,
            quarters=len(np.unique(keys[:, 1])),
            counts_by_product=np.bincount(keys[:, 0]).tolist(),
            counts_by_quarter=np.unique(keys[:, 1], return_counts=True)[1].tolist(),
            mse={k: float(e.mean()) for k, e in err.items()},
            comparisons=results,
            signal=signal,
        ),
    )


if __name__ == "__main__":
    main()
