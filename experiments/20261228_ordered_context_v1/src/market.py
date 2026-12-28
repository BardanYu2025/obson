"""Training-era price arithmetic, no weights or fitting."""

import sys
import json
from pathlib import Path
import numpy as np
from checks import seal, ensure, ROOT, sha

BLOCK = 28 * 1440


def windows(folder):
    for key, spec in json.loads((ROOT / "configs/tape.json").read_text())[
        "files"
    ].items():
        f = folder / key
        ensure(f.stat().st_size == spec["bytes"] and sha(f) == spec["sha256"], key)
    rows = [
        (p, contract, i)
        for p, contract, period, split, start, n in json.loads(
            (folder / "runs.json").read_text()
        )
        if period == 1 and split == "train"
        for i in range(start, start + n - 511, 512)
    ]
    products = sorted({t[0] for t in rows})
    ensure(len(rows) == 39681 and len(products) == 39, "scope")
    ensure(
        not set(products).intersection({"lh", "IF", "sn", "OI", "SA"}), "sealed product"
    )
    ensure(all(prev[2] + 512 <= nxt[2] for prev, nxt in zip(rows, rows[1:])), "overlap")
    return rows, products[::5]


def support(mask, product, block):
    _, n = np.unique(block[mask], return_counts=True)
    return dict(
        windows=int(mask.sum()),
        products=len(np.unique(product[mask])),
        blocks=len(n),
        effective=float(n.sum() ** 2 / (n @ n)) if len(n) else 0.0,
    )


def rank(x):
    # Exact mid-ranks. Preserve the timestamp and OHLC identity of each observation.
    q = x.reshape(len(x), -1)
    s = np.sort(q, axis=1)
    return (
        np.stack(
            [
                np.searchsorted(v, u, "left") + np.searchsorted(v, u, "right") - len(v)
                for u, v in zip(q, s)
            ]
        )
        / q.shape[1]
    )


def contrasts(x, sizes):
    rs = []
    for k in sizes:
        y = rank(x[:, -k:])
        v = y / np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1e-20)
        a, b, c = v.reshape(-1, 3, v.shape[1]).transpose(1, 0, 2)
        rs.append((a * (b - c)).sum(-1))
    return np.stack(rs, axis=1)


def conflict(r):
    return (r.max(1) >= 0.1) & (r.min(1) <= -0.1)


def group(ids, g, prod, tape, start, tm):
    # Random disjoint triples, discard invalid product combinations before looking at prices.
    u = g.permutation(ids)[: len(ids) // 3 * 3].reshape(-1, 3)
    u = u[(np.diff(np.sort(prod[u], axis=1), axis=1) > 0).all(1)]
    before = tm[u[:, 0]] > tm[u[:, 1:]].max(1)
    d = np.concatenate(
        [
            contrasts(tape[start[a.ravel(), None] + np.arange(512), 1:], (64, 128, 512))
            for a in np.array_split(u, 20)
        ]
    )
    bad = conflict(d)

    def counts(mask):
        return support(mask, prod[u[:, 0]], tm[u[:, 0]] // BLOCK)

    return dict(
        total=len(u),
        strong=counts(bad),
        strict_before=int(before.sum()),
        early_references=counts(bad & before),
        mean_min_single_scalar_squared_error=float(np.mean(d.var(1))),
        pair_conflicts=[int(conflict(d[:, a]).sum()) for a in [[0, 1], [0, 2], [1, 2]]],
    )


def run(folder):
    stamp = seal()
    rows, held = windows(folder)
    names = np.array([k[0] for k in rows])
    prod = np.unique(names, return_inverse=True)[1]
    use = np.isin(names, held)
    start = np.array([k[2] for k in rows])
    tape = np.memmap(folder / "bars.i8", "<i8", mode="r").reshape(-1, 5)
    tm = tape[start + 511, 0]
    ensure(tm.max() < np.datetime64("2022-10-01", "m").astype(int), "training era only")
    g = np.random.default_rng(17117)
    groups = {
        k: group(np.flatnonzero(m), g, prod, tape, start, tm)
        for k, m in [("reserved", use), ("remaining", ~use)]
    }
    a = groups["reserved"]["strong"]
    return dict(
        release=stamp,
        windows=len(rows),
        reserved=held,
        groups=groups,
        passed=a["windows"] >= 100 and a["products"] >= 5 and a["effective"] >= 16,
    )


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), allow_nan=False, indent=2))
