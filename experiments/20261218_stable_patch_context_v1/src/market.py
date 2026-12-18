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


def qualify(p, b, ids, clock):
    # Same product, same 28-day group, sort by center start time of
    # day, pair consecutive, drop unmatched last. Never based on returns.
    result = []
    for i in np.unique(p):
        for j in np.unique(b[p == i]):
            h = np.flatnonzero((p == i) & (b == j))
            h = h[np.lexsort((ids[h], clock[h]))]
            result.extend(h[: len(h) // 2 * 2].reshape(-1, 2).tolist())
    return np.asarray(result, dtype=int).reshape(-1, 2)


def contrasts(y, s, f):
    def err(pred):
        return np.square(y - pred).sum(-1).mean(1)

    right = 0.75 * s + 0.25 * f
    swapped = 0.75 * s + 0.25 * f[:, ::-1]
    return np.column_stack([err(a) for a in (right, swapped, s, 0.75 * s, 0.0)])


def assess(v, b, p):
    days, size = np.unique(b, return_counts=True)
    sums = np.zeros((len(days), 5))
    np.add.at(sums, np.searchsorted(days, b), v)
    r = np.random.default_rng(42173)
    ids = r.integers(0, len(days), (10000, len(days)))
    boot = sums[ids].sum(1)

    def gain(x):
        return 1 - x[..., 0:1] / x[..., 1:]

    half = [float(gain(v[np.isin(b, h)].sum(0))[0]) for h in np.array_split(days, 2)]
    wins = int(
        sum(v[p == prod, 0].sum() < v[p == prod, 1].sum() for prod in np.unique(p))
    )
    return dict(
        pairs=len(v),
        products=len(np.unique(p)),
        blocks=len(days),
        effective=float(len(v) ** 2 / (size @ size)),
        errors=v.mean(0).tolist(),
        gains=gain(v.sum(0)).tolist(),
        interval=np.quantile(gain(boot), [0.005, 0.995], axis=0).tolist(),
        halves=half,
        product_wins=wins,
    )


def evidence(bars, idx, p, b, n, folder):
    # Compute the shared product unit from the SAME visible suffix.
    # Do not give the short baseline any extra observations.
    win = idx + n - 512
    groups = np.array_split(np.arange(len(idx)), (len(idx) + 63) // 64)
    a = []
    for g in groups:
        h = bars["x"][win[g, None] + np.arange(1, 161), 1:3]
        a.append(np.log(h[:, :, 0] / h[:, :, 1]).mean(1))
    x = np.concatenate(a)
    scale = np.array([np.median(x[p == i]) for i in np.unique(p)])[
        np.unique(p, return_inverse=True)[1]
    ]
    assert min(scale) > 0
    z = []
    for g in groups:
        history = (
            np.log(bars["x"][idx[g, None] + np.arange(1, n + 1), 3]) / scale[g, None]
        )
        y, l, r = regions(history[:, -512:])
        z.append(np.stack([y, (l + r) / 2, curve(history[:, :-512])], 1))
    z = np.concatenate(z)
    assert np.isfinite(z).all()
    clock = bars["m"][win + 225] % 1440
    pair = qualify(p, b, idx, clock)
    if len(pair) < 100:
        return dict(pairs=len(pair), passes=False)
    i, j = pair.T
    assert (
        (b[i] == b[j]).all()
        and (p[i] == p[j]).all()
        and np.unique(pair).size == pair.size
    )
    v = contrasts(*[z[pair, k] for k in range(3)])
    exact = clock[i] == clock[j]
    np.savez_compressed(
        folder / f"groups-{n}.npz", errors=v, blocks=b[i], products=p[i], exact=exact
    )
    report = assess(v, b[i], p[i])
    report["exact"] = int(exact.sum())
    if exact.sum() >= 100:
        report["exact_gain"] = float(1 - v[exact, 0].sum() / v[exact, 1].sum())
    report["passes"] = bool(
        len(pair) >= 2000
        and report["products"] >= 30
        and report["blocks"] >= 20
        and report["effective"] >= 16
        and report["gains"][0] >= 0.005
        and min(report["interval"][0]) > 0
        and min(report["halves"]) > 0
        and report["product_wins"] >= 0.60 * report["products"]
        and report.get("exact_gain", 1) > 0
    )
    return report


def run(folder):
    folder.mkdir(exist_ok=False, parents=True)
    out = {}
    for n in [128, 256, 512, 1024, 2048, 4096]:
        bars, keep = get(n)
        idx, p, b = map(np.asarray, zip(*keep))
        digest = hashlib.sha256(idx.astype("<i8").tobytes()).hexdigest()
        if n == 512:
            assert (
                digest
                == "6c95cf2141118254e09845037ced5f39dd54fe7d854c09743749acd597274a8d"
            )
        out[n] = dict(
            windows=len(idx),
            products=len(np.unique(p)),
            blocks=len(np.unique(b)),
            address=digest,
        )
        if n in (1024, 2048):
            out[n]["check"] = evidence(bars, idx, p, b, n, folder)
        print(n, out[n])
    (folder / "panel.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
