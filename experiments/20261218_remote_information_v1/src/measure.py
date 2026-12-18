"""Test conditional order information with no fitting or neural operation."""

from pathlib import Path
import numpy as np
import itertools
import json
import sys
import hashlib
from .source import get


def residual(abc):
    # time order only: subtract the mean over all six transformations
    f = np.stack(
        [np.ones_like(abc), 1 / np.hypot(1, abc), abc / np.hypot(1, abc)], -1
    ) / np.sqrt(2)
    z = np.einsum("...i,...j,...k->...ijk", f[..., 0, :], f[..., 1, :], f[..., 2, :])
    ix = tuple(range(z.ndim - 3))
    symmetric = (
        sum(
            z.transpose(ix + order)
            for order in itertools.permutations(range(z.ndim - 3, z.ndim))
        )
        / 6.0
    )
    return (z - symmetric).reshape(abc.shape[:-1] + (27,))


def curve(x):
    # within-range changes ONLY, never across even one cut
    dr = np.diff(x, axis=1)
    triples = np.lib.stride_tricks.sliding_window_view(dr, 3, axis=1)
    return residual(triples).mean(1)


def regions(x):
    y = curve(x[:, 224:288])
    local = (curve(x[:, 192:224]) + curve(x[:, 288:320])) / 2
    far = (curve(x[:, :160]) + curve(x[:, 352:])) / 2
    return y, local, far


def compare(y, local, far):
    # arrays shape [pair, 2, channels]. Both directions share each pair.
    def mean(a):
        return (a * a).sum(-1).mean(1)

    here = mean(y - 0.5 * (local + far))
    wrong = mean(y - 0.5 * (local + far[:, ::-1]))
    return np.stack(
        [
            wrong - here,
            wrong,
            here,
            mean(y - local),
            mean(y),
            mean(y - far[:, ::-1]) - mean(y - far),
        ],
        1,
    )


def qualify(p, b, ids, clock):
    # Same product, same 28-day group, sort by center start time of
    # day, pair consecutive, drop unmatched last. Never based on returns.
    result = []
    for i in np.unique(p):
        for j in np.unique(b[p == i]):
            h = np.flatnonzero((p == i) & (b == j))
            h = h[np.lexsort((ids[h], clock[h]))]
            result.extend(h[: len(h) // 2 * 2].reshape(-1, 2).tolist())
    return np.asarray(result)


def assess(vals, blocks, products):
    days, size = np.unique(blocks, return_counts=True)
    sums = np.zeros((len(days), vals.shape[1]))
    np.add.at(sums, np.searchsorted(days, blocks), vals)
    # bootstrap entire time groups across all products
    r = np.random.default_rng(42173)
    ids = r.integers(0, len(days), (10000, len(days)))
    moments = sums[ids].sum(1) / size[ids].sum(1, keepdims=True)
    mu = vals.mean(0)
    half = np.array_split(days, 2)
    return dict(
        pairs=len(vals),
        blocks=len(days),
        products=len(np.unique(products)),
        effective=float(size.sum() ** 2 / (size @ size)),
        moments=mu.tolist(),
        gain=float(mu[0] / mu[1]),
        interval=np.quantile(moments[:, 0] / moments[:, 1], [0.005, 0.995]).tolist(),
        halves=[
            float(
                vals[np.isin(blocks, p), 0].mean() / vals[np.isin(blocks, p), 1].mean()
            )
            for p in half
        ],
        product_wins=int(
            sum(vals[products == i, 0].mean() > 0 for i in np.unique(products))
        ),
        far_only_gain=float(mu[5]),
        far_only_interval=np.quantile(moments[:, 5], [0.005, 0.995]).tolist(),
    )


def run(folder):
    folder.mkdir(exist_ok=False, parents=True)
    bars, keep = get()
    idx, p, b = map(np.asarray, zip(*keep))
    digest = hashlib.sha256(idx.astype("<i8").tobytes()).hexdigest()
    assert digest == "6c95cf2141118254e09845037ced5f39dd54fe7d854c09743749acd597274a8d"

    def quotes(g):
        return bars["x"][idx[g, None] + np.arange(1, 513), :4]

    # Scale is calculated solely on the first visible, remote part of each
    # training window. No amplitude of a hidden quote affects an input.
    groups = np.array_split(np.arange(len(idx)), 192)
    x = []
    for g in groups:
        q = quotes(g)
        x.append(np.log(q[:, :160, 1] / q[:, :160, 2]).mean(1))
    x = np.concatenate(x)
    scale = np.array([np.median(x[p == i]) for i in np.unique(p)])[
        np.unique(p, return_inverse=True)[1]
    ]
    assert min(scale) > 0
    z = np.concatenate(
        [
            np.stack(regions(np.log(quotes(g)[:, :, 3]) / scale[g, None]), 1)
            for g in groups
        ]
    )
    assert np.isfinite(z).all()
    clock = bars["m"][idx + 225] % 1440
    pair = qualify(p, b, idx, clock)
    a, c = pair.T
    assert (
        (p[a] == p[c]).all()
        and (b[a] == b[c]).all()
        and np.unique(pair).size == pair.size
    )
    gap = np.abs(clock[a] - clock[c])
    gap = np.minimum(gap, 1440 - gap)
    exact = gap == 0
    v = compare(*[z[pair, i, :] for i in range(3)])
    assert np.allclose(
        v[:, 0],
        ((z[a, 2] - z[c, 2]) * (z[a, 0] - z[c, 0] - 0.5 * (z[a, 1] - z[c, 1]))).sum(1)
        * 0.5,
        atol=1e-12,
    )
    out = dict(
        source=digest,
        clock_gap_minutes=np.percentile(gap, [0, 25, 50, 75, 100]).tolist(),
        exact=int(exact.sum()),
        all=assess(v, b[a], p[a]),
    )
    if exact.sum() >= 100:
        out["exact_clock"] = assess(v[exact], b[a][exact], p[a][exact])
    # Only fixed arithmetic is saved. No actual prices or addresses in the report.
    np.savez_compressed(
        folder / "groups.npz", measures=v, blocks=b[a], products=p[a], clock_gap=gap
    )
    (folder / "panel.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
