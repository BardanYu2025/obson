"""Price-only conditional codelengths on the locked training panel."""

import sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from frames import parent_runs, forbidden, CUT
from base import ROOT, read, sha, digest, save, ensure

SPAN = 28 * 1440


def collect(tape, pack):
    x, by, held = parent_runs(tape)
    exc = forbidden(pack)
    panels = defaultdict(list)
    for (product, c), runs in by.items():
        for first, last in runs[1]:
            for i in range(first, last - 511, 512):
                a, b = x[i, 0], x[i + 511, 0]
                if a < CUT or any(a < y and b >= s for s, y in exc[c]):
                    continue
                u = x[i : i + 512]
                ensure(np.all(np.diff(u[:, 0]) > 0) and np.all(u[:, 1:] > 0), "prices")
                panels["other" if product in held else "later"].append(
                    (product, c, i, u)
                )
    ensure(
        {k: len(v) for k, v in panels.items()} == {"other": 2159, "later": 9901},
        "support",
    )
    return panels


import math

LG = np.array([math.lgamma(n + 0.5) - math.lgamma(0.5) for n in range(514)])
LN = np.array([math.lgamma(n + 1.0) for n in range(514)])


def kt(c):
    return (LG[c].sum(-1) - LN[c.sum(-1)]).sum(-1) / math.log(2)


def bits(chunks):
    # Each block begins with a publicly given direction. Zeros are side information.
    # Sum probabilities of all change locations, never keep only the best.
    cs = chunks.cumsum(1)
    left = cs[:, :-1]
    right = cs[:, [-1]] - left
    b = kt(left) + kt(right) - kt(cs[:, [-1]])
    return np.logaddexp2.reduce(b, axis=1) - math.log2(b.shape[1])


def counts(s):
    prev, cur = s[:, :, :-1], s[:, :, 1:]
    return np.stack(
        [
            np.stack([((prev == p) & (cur == d)).sum(2) for d in (-1, 1)], 2)
            for p in (-1, 1)
        ],
        2,
    )


def interval(vals, block):
    dates, ix = np.unique(block, return_inverse=True)
    y = np.bincount(ix, weights=vals)
    n = np.bincount(ix)
    g = np.random.default_rng(12732).integers(len(n), size=(4096, len(n)))
    sims = y[g].sum(1) / n[g].sum(1)
    return [float(vals.mean()), *np.quantile(sims, [0.025, 0.975]).tolist()]


def check(q, block, scale):
    a = q.reshape(len(q), 16, -1, scale, 4)
    sign = np.sign(a[:, :, :, -1, 3] - a[:, :, :, 0, 0])
    cnt = counts(sign)
    orig = bits(cnt)
    alt = bits(cnt.sum(2, keepdims=True))
    rng = np.random.default_rng(2704)
    per = []
    for j in range(24):
        # Keep all in-block transitions, quiet bars, amplitudes and identities together.
        v = cnt[np.arange(len(q))[:, None], rng.random((len(q), 16)).argsort(1)]
        val = bits(v)
        per.append(np.stack((val, val > 1, bits(v.sum(2, keepdims=True))), 1))
    null = np.stack(per).mean(0)
    delta = orig - null[:, 0]
    excess = interval(delta, block)
    tail = interval((orig > 1).astype(float) - null[:, 1], block)
    direction = interval(alt - null[:, 2], block)
    extra = interval(delta - (alt - null[:, 2]), block)
    return dict(
        valid_transitions=np.quantile(cnt.sum((1, 2, 3)), [0.1, 0.5, 0.9]).tolist(),
        mean_bits=float(orig.mean()),
        shuffle_mean=float(null[:, 0].mean()),
        excess=excess,
        tail=float((orig > 1).mean()),
        shuffle_tail=float(null[:, 1].mean()),
        excess_tail=tail,
        sign_only=direction,
        added_vs_sign=extra,
        gate=bool(excess[1] > 0 and tail[1] > 0),
    )


def main(tape, pack, path):
    for f, h in read(ROOT / "release.json")["files"].items():
        ensure(sha(ROOT / f) == h, f)
    out = dict(release=sha(ROOT / "release.json"), panels={})
    for name, rows in sorted(collect(tape, pack).items()):
        q = np.stack([u[:, 1:] for p, c, i, u in rows])
        dates = np.array([u[-1, 0] // SPAN for p, c, i, u in rows])
        n = np.unique(dates, return_counts=True)[1].astype(float)
        eff = float(n.sum() ** 2 / (n @ n))
        obj = dict(
            n=len(rows),
            products=len({p for p, c, i, u in rows}),
            blocks=len(n),
            effective=eff,
            addresses=digest([[p, c, i] for p, c, i, u in rows]),
        )
        for s in [1, 4]:
            obj[str(s)] = check(q, dates, s)
        out["panels"][name] = obj
    out["support"] = all(
        x["effective"] >= 12 and x["1"]["gate"] for x in out["panels"].values()
    )
    save(path, out)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
