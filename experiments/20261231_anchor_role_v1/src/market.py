"""Chronological accumulation and same-chart controls. No neural code."""

import sys
from pathlib import Path
import numpy as np
from frames import parent_runs, forbidden, CUT
from base import read, save, ensure, sha, ROOT
from role import tables, roles, unseen, select


def repeated(x):
    high = x[:, :, 1].max(1)
    low = x[:, :, 2].min(1)
    s = np.sign(2 * x[:, :, 3] - high[:, None] - low[:, None])
    return (4 * abs(x[:, -1, 3] - x[:, 0, 0]) <= high - low) & np.asarray(
        [np.count_nonzero(np.diff(row[row != 0])) >= 4 for row in s]
    )


def values(x):
    n = x.shape[1]
    c = x[:, :, 3]
    choices = tables(c, 8)
    calc = roles(choices)
    target = unseen(x, 8)
    ix = np.arange(n // 4, 3 * n // 4, 8)
    level = c[:, ix]
    center = -np.abs(level - np.median(c, -1, keepdims=True))
    width = x[:, ix, 1] - x[:, ix, 2]
    # Exchange outer quarters, preserve the fixed middle, original coordinates,
    # total price distribution, and first and last 16 bars.
    order = np.arange(n)
    order[16 : n // 4] = np.arange(3 * n // 4, n - 16)
    order[3 * n // 4 : n - 16] = np.arange(16, n // 4)
    alt = x[:, order]
    ensure(np.array_equal(alt[:, ix], x[:, ix]), "middle")
    y2 = unseen(alt, 8)
    altchoices = tables(alt[:, :, 3], 8)
    altpred = roles(altchoices)

    def both(s):
        return np.stack([s, s], axis=1)

    base = dict(
        truth=target,
        known=calc,
        median=both(center),
        width=both(width),
        aligned_pair=altpred,
    )
    results = {k: select(v, target) for k, v in base.items()}
    # Compare the two versions on average. Permuted selection, identity preserved exactly.
    scores = select(calc, target) + select(altpred, y2)
    swap = select(altpred, target) + select(calc, y2)
    results["change"] = scores - swap
    results["both"] = select(target, target) + select(y2, y2)
    results["movement"] = ((choices - altchoices) ** 2).sum(-1).mean((1, 2))
    # clear unique first choice in both versions, count should-switch/hold.
    target, y2, calc, altpred = [np.round(v, 10) for v in (target, y2, calc, altpred)]
    ok = ((target == target.max(-1, keepdims=True)).sum(-1) == 1) & (
        (y2 == y2.max(-1, keepdims=True)).sum(-1) == 1
    )
    p = target.argmax(-1) == y2.argmax(-1)

    def wins(u, t):
        top = u == u.max(-1, keepdims=True)
        return (top * (t == t.max(-1, keepdims=True))).sum(-1) / top.sum(-1)

    hits = wins(calc, target) * wins(altpred, y2)
    results["retain"] = np.concatenate(
        [ok & p, ok & ~p, hits * ok * p, hits * ok * (~p)], -1
    )
    return results


def report(rows):
    x = np.stack([r[0][:, 1:] for r in rows])
    date = np.array([r[1] for r in rows]) // (28 * 1440)
    seq = [values(x[j : j + 192]) for j in range(0, len(x), 192)]
    results = {k: np.concatenate([v[k] for v in seq]) for k in seq[0]}
    out = {}
    for key, f in [("all", np.ones(len(rows), bool)), ("repeat", repeated(x))]:
        blocks, j = np.unique(date[f], return_inverse=True)
        counts = np.bincount(j)
        v = {k: a[f] for k, a in results.items()}
        scales = v["truth"].sum(0)[:2]
        means = {
            k: (a.sum(0) / np.tile(scales, 2)).tolist()
            for k, a in v.items()
            if k in ("truth", "known", "median", "width", "aligned_pair")
        }
        # align original chart to purpose vs switching purposes; and changing backgrounds.
        vals = np.column_stack(
            (
                v["truth"][:, :2],
                v["known"][:, :2] - v["known"][:, 2:],
                v["both"][:, :2],
                v["change"][:, :2],
            )
        )
        agg = np.zeros((len(blocks), 8))
        np.add.at(agg, j, vals)
        weights = np.random.default_rng(6192).multinomial(
            len(blocks), np.full(len(blocks), 1 / len(blocks)), 4000
        )

        def ratios(a):
            return a[..., [2, 3, 6, 7]] / a[..., [0, 1, 4, 5]]

        change = ratios(agg.sum(0))
        band = np.quantile(ratios(weights @ agg), [0.025, 0.975], axis=0)
        out[key] = dict(
            count=int(f.sum()),
            blocks=len(blocks),
            effective=float(f.sum() ** 2 / (counts @ counts)),
            means=means,
            order_change=float(v["movement"].mean()),
            keep_flip=v["retain"].sum(0).tolist(),
            difference=change.tolist(),
            interval=band.tolist(),
            by_block=dict(zip(map(str, blocks), agg.tolist())),
        )
    return out


def main(tape, pack, target):
    for file, v in read(ROOT / "release.json")["files"].items():
        ensure(sha(ROOT / file) == v, file)
    x, by, reserved = parent_runs(tape)
    exc = forbidden(pack)
    panels = {}
    for (p, c), runs in by.items():
        for i, j in runs[1]:
            for k in range(i, j - 511, 512):
                a, b = x[k, 0], x[k + 511, 0]
                if (
                    a < CUT <= b
                    or (b < CUT and p in reserved)
                    or any(a < y and b >= u for u, y in exc[c])
                ):
                    continue
                name = "early" if b < CUT else ("other" if p in reserved else "later")
                panels.setdefault(name, []).append((x[k : k + 512, :], b, p))
    ensure(
        {k: len(v) for k, v in panels.items()}
        == dict(early=15621, later=9901, other=2159),
        "panels",
    )
    save(
        target,
        dict(
            release=sha(ROOT / "release.json"),
            panels={k: report(panels[k]) for k in ["later", "other"]},
        ),
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
