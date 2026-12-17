"""Only true training quotes. Match exact returning turns before selecting a readout."""

import sys
import json
from collections import Counter
from pathlib import Path
import numpy as np
from .addresses import ROOT, singles, load, sha


def matching(price, contract, block, low=128, high=447):
    # Adjacent changes (a,-a) and (-a,a) of identical size in original quote units.
    d = np.diff(price, axis=1)
    first = d[:, low - 1 : high]
    second = d[:, low : high + 1]
    row, k = np.nonzero((first != 0) & (first == -second))
    a = first[row, k]
    if not len(row):
        return np.empty((0, 3), dtype="i8"), 0
    idx = np.lexsort((row, a > 0, abs(a), k, contract[row], block[row]))
    start = np.r_[
        True,
        (np.diff(block[row[idx]]) != 0)
        | (np.diff(contract[row[idx]]) != 0)
        | (np.diff(k[idx]) != 0)
        | (np.diff(abs(a[idx])) != 0),
    ]
    candidates = []
    edges = np.r_[np.flatnonzero(start), len(row)]
    for j in np.flatnonzero(np.diff(edges) > 1):
        p = idx[edges[j] : edges[j + 1]]
        neg = p[a[p] < 0]
        pos = p[a[p] > 0]
        for left, r in zip(neg, pos):
            candidates.append((int(row[left]), int(row[r]), int(k[left] + low)))
    result = []
    used = set()
    rng = np.random.default_rng(71297)
    for j in rng.permutation(len(candidates)):
        u, v, t = candidates[j]
        if u in used or v in used:
            continue
        used.update((u, v))
        result.append((u, v, t) if rng.integers(2) == 0 else (v, u, t))
    return np.array(result, dtype="i8").reshape(-1, 3), int(len(row))


def measure(q, pairs, rank):
    # Only read compressed changes at the two actual bars, never truncate the raw series.
    out = {}
    for layout in ("rolling", "anchored"):
        pred = []
        for j in (0, 1, 32, 33, 64):
            start = j if layout == "rolling" or j == 0 else 64
            n = 512 + j - start
            col = pairs[:, 2] - start
            a = np.repeat(col, 2)
            w = q[:, start : start + n]
            # First return measured from the first open of this window.
            x = np.column_stack([w[:, 0, 1] / w[:, 0, 0], w[:, 1:, 1] / w[:, :-1, 1]])
            r = np.log(x)
            if rank >= n:
                u = r[np.arange(len(r)), a]
                v = r[np.arange(len(r)), a + 1]
            else:
                t = np.cos(
                    np.pi * (np.arange(n) + 0.5)[:, None] * np.arange(rank) / n
                ) * np.sqrt(2 / n)
                t[:, 0] /= np.sqrt(2)
                z = r @ t
                u = (z * t[a]).sum(1)
                v = (z * t[a + 1]).sum(1)
            pred.append(np.where(u * v < 0, np.sign(u), 0).reshape(-1, 2))
        out[layout] = np.stack(pred, 1).astype("i1")
    return out


def verify(price, c, b, pairs):
    ids = pairs[:, :2]
    assert np.unique(ids).size == ids.size
    i, j = ids.T
    assert np.array_equal(c[i], c[j]) and np.array_equal(b[i], b[j])
    t = pairs[:, 2, None]
    d = price[ids, t] - price[ids, t - 1]
    assert (d[:, 1] == -d[:, 0]).all() and (d != 0).all()
    assert np.array_equal(price[ids, t - 1], price[ids, t + 1])
    return np.sign(d).astype("i1")


def main():
    bars, runs = load(Path(sys.argv[1]))
    all_rows = singles(runs, bars, "train", 576)
    dev = singles(runs, bars, "development", 576)
    origin = np.array([i for p, i in all_rows])
    locations = np.array([v[4] for v in runs])
    if not (np.diff(locations) > 0).all():
        raise ValueError("catalogue must be ordered")
    groups = np.searchsorted(locations, origin, side="right") - 1
    codes = np.array([runs[row][1] for row in groups])
    for (pr, i), g in zip(all_rows, groups, strict=True):
        assert (
            runs[g][0] == pr
            and runs[g][2:4] == [1, "train"]
            and i + 576 <= sum(runs[g][4:6])
        )
    contract = np.unique(codes, return_inverse=True)[1]
    block = bars["time"][origin] // 40320
    close = bars["quote"][origin[:, None] + np.arange(576), 3]
    if np.max(abs(close * 1.0e4 - np.rint(close * 1.0e4))) > 1.0e-5:
        raise ValueError("quote precision")
    price = np.rint(close * 1.0e4).astype("i8")
    pairs, total = matching(price, contract, block)
    labels = verify(price, contract, block, pairs)
    used = pairs[:, 0]
    prod = Counter(all_rows[i][0] for i in used)
    periods = Counter(int(i) for i in block[used])
    report = dict(
        release=sha(ROOT / "release.json"),
        parents=len(origin),
        strict=int(total),
        pairs=len(pairs),
        products=dict(prod),
        blocks=periods,
        dev_origins=len(dev),
        dev_blocks=len({int(bars["time"][i]) // 40320 for p, i in dev}),
        by_read={},
    )
    table = dict(
        t=pairs[:, 2], row=origin[pairs[:, :2]], block=block[used], labels=labels
    )
    if len(pairs):
        ids = origin[pairs[:, :2].reshape(-1)]
        q = bars["quote"][ids[:, None] + np.arange(576)][:, :, [0, 3]]
        for rank in [48, 256, 512]:
            for layout, p in measure(q, pairs, rank).items():
                name = f"{layout}_{rank}"
                table[name] = p
                ok = p == labels[:, None, :]
                report["by_read"][name] = dict(
                    single=float(ok.mean()),
                    both=int(ok[:, 2:4].all((1, 2)).sum()),
                    switch=int(ok[:, :2].all((1, 2)).sum()),
                    hold=int(ok.all((1, 2)).sum()),
                )
                if rank == 512:
                    assert ok.all()
    report["eligible"] = bool(
        len(pairs) >= 1500
        and len(prod) >= 30
        and len(periods) >= 60
        and max(periods.values()) <= 0.08 * len(pairs)
    )
    out = ROOT / "runs/check"
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out / "addresses.npz", **table)
    report["sha256"] = sha(out / "addresses.npz")
    (out / "support.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(len(pairs), len(prod), len(periods), report["eligible"], report["by_read"])


if __name__ == "__main__":
    main()
