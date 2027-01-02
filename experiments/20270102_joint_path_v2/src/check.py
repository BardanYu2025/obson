"""Stage 248. Immutable history only. No neural execution."""

from pathlib import Path
import hashlib
import sys
import numpy as np
from windows import collect, pieces, COUNTS, SPAN, LEVELS
from frames import CUT
from base import ROOT, sha, ensure, read, save, digest
from contrast import evaluate
from witness import controls


def stamp(x):
    return hashlib.sha256(np.ascontiguousarray(x, dtype="<i8").tobytes()).hexdigest()


def exclusive(parent, start, end):
    # Reject all timed rows of any mother straddling different block/half roles.
    # Compute before shuffling. No prices or direction labels used.
    half = np.where(
        end % SPAN < 13 * 1440, 0, np.where(start % SPAN >= 15 * 1440, 1, -1)
    )
    timed = np.flatnonzero((half >= 0) & (start // SPAN != CUT // SPAN))
    role = 2 * (start[timed] // SPAN) + half[timed]
    _, g = np.unique(parent[timed], return_inverse=True)
    lo = np.full(len(timed), np.iinfo(np.int64).max, dtype=np.int64)
    hi = np.full(len(timed), np.iinfo(np.int64).min, dtype=np.int64)
    np.minimum.at(lo, g, role)
    np.maximum.at(hi, g, role)
    return half, timed[lo[g] == hi[g]], len(timed)


def quartets(rows, w):
    m, y, wn, wf, info = pieces(rows, w)
    info.update(hash=stamp(m), source_bytes=stamp(y))
    for weights in (wn, wf):
        ensure(abs(weights.sum() - info["matched"]) < 1e-6, "old mass")
    # Assign each record to its pre-existing 512-bar parent, and its place in the block.
    anchors = np.array([r[2] for r in rows])
    clocks = np.stack([r[-1][:, 0] for r in rows])
    order = np.argsort(anchors)
    t = m[:, 5]
    p = order[np.searchsorted(anchors[order], t, side="right") - 1]
    offset = t - anchors[p]
    ensure(((offset >= 0) & (offset + 6 * w <= 512)).all(), "address")
    start = clocks[p, offset]
    end = clocks[p, offset + 6 * w - 1]
    ensure(
        np.array_equal(start // SPAN, m[:, 1]) and np.all(end - start == 6 * w - 1),
        "time",
    )
    half, valid, total = exclusive(p, start, end)
    info.update(timed=total, excluded_role_overlap=total - len(valid))
    ensure(len(valid) > 0, "no disjoint roles")
    # Pair opposite cells in different halves. Rotate which half supplies A-.
    # Group by product, time block, fixed context and A-sign XOR time half.
    flip = half[valid] ^ (m[valid, 3] // 2)
    keys, g = np.unique(
        np.column_stack((m[valid, :3], flip)), axis=0, return_inverse=True
    )
    cells = g * 4 + m[valid, 3]
    counts = np.bincount(cells, minlength=4 * len(keys)).reshape(-1, 4)
    size = counts.min(1)
    offsets = np.cumsum(counts) - counts.ravel()
    rng = np.random.default_rng(248)
    ix = valid[np.lexsort((rng.random(len(cells)), cells))]
    group = np.repeat(np.arange(len(keys)), size)
    ensure(len(group) > 0, "no complete matches")
    rank = np.arange(len(group)) - np.repeat(np.cumsum(size) - size, size)
    selected = ix[offsets[4 * group[:, None] + np.arange(4)] + rank[:, None]]
    ensure(len(np.unique(selected)) == selected.size, "duplicate")
    ensure(
        np.all(m[selected, 3] == np.arange(4))
        and np.all(m[selected, :3] == keys[group, None, :3]),
        "cross",
    )
    for i, j in ((0, 3), (1, 2)):
        ensure(
            np.all(p[selected[:, i]] != p[selected[:, j]])
            and np.all(abs(start[selected[:, i]] - start[selected[:, j]]) >= 2 * 1440),
            "same parent or shock",
        )
    meta = keys[group]
    info.update(
        quartets=len(meta),
        matched_groups=int(np.count_nonzero(size)),
        retained_fraction=selected.size / info["used"],
        by_flip=np.bincount(meta[:, 3], minlength=2).tolist(),
        context=np.bincount(meta[:, 2], minlength=LEVELS).tolist(),
        selected=stamp(m[selected]),
        hidden=stamp(y[selected]),
    )
    return meta, y[selected].reshape(-1, 4, w, 4), info


def stats(meta, vals, coverage):
    _, t = np.unique(meta[:, 1], return_inverse=True)
    _, q = np.unique(meta[:, 0], return_inverse=True)
    n = np.bincount(t)
    b, k = len(n), int(q.max() + 1)
    eff = n.sum() ** 2 / float(n @ n)
    draws = np.random.default_rng(117).integers(0, b, (4096, b))
    den = n[draws].sum(1)
    enough = bool(
        coverage
        and b >= 16
        and eff >= 16
        and k >= 4
        and len(meta) >= 125
        and len(np.unique(meta[:, :3], axis=0)) >= 100
    )

    def measure(x):
        ensure(np.all(np.isfinite(x)), "finite")
        a, f = np.bincount(t, weights=x), np.bincount(q, weights=x)
        lo, hi = np.quantile(a[draws].sum(1) / den, [0.025, 0.975])
        pos = int((a > 0).sum())
        products = int((f > 0).sum())
        total = float(x.sum())
        return dict(
            mean=float(x.mean()),
            interval=[float(lo), float(hi)],
            blocks=pos,
            products=products,
            flip=[
                float(x[meta[:, 3] == h].mean()) if np.any(meta[:, 3] == h) else None
                for h in (0, 1)
            ],
            stable=bool(
                enough
                and lo > 0
                and 2 * pos > b
                and 2 * products > k
                and total > max(a.max(), f.max())
            ),
        )

    facts = {name: measure(x) for name, x in vals.items()}

    def gate(names):
        return all(
            facts[name]["stable"]
            and all(v is not None and v > 0 for v in facts[name]["flip"])
            for name in names
        )

    return dict(
        blocks=b,
        products=k,
        effective=eff,
        support=enough,
        stats=facts,
        additive=gate(["bits_base"]),
        convolution=gate(["sum_price", "sum_direction", "sum_inner", "sum_mid_sign"]),
        odds=gate(
            [
                "bits_odds",
                "bits_bag",
                "bits_ends",
                "bits_left",
                "bits_right",
                "bits_background",
            ]
        ),
    )


def panel(a, x, b, y):
    result = {}
    missing = []
    for j in np.unique(b[:, 2]):
        first = a[:, 2] == j
        second = b[:, 2] == j
        if not first.any():
            missing.append(int(j))
            continue
        d = evaluate(x[first], y[second])
        for k, v in d.items():
            result.setdefault(k, np.zeros(len(b)))[second] = v
    ensure(bool(result), "no aligned panels")
    # A missing context contributes neutral 0 to contrasts, blocks the entire gate.
    return dict(unsupported=missing, **stats(b, result, not missing))


def run(panels):
    res = {}
    for w in (4, 8):
        a, x, info = quartets(panels["early"], w)
        item = res[str(w)] = dict(early=info)
        print("early", w, len(a), flush=True)
        for key in COUNTS:
            b, y, info = quartets(panels[key], w)
            ensure(a[:, 1].max() < b[:, 1].min() - 1, "time guard")
            score = panel(a, x, b, y)
            item[key] = dict(sample=info, **score)
            print(
                key,
                w,
                len(b),
                score["support"],
                score["convolution"],
                score["odds"],
                flush=True,
            )
    passed = all(
        res[w][name][g] for w in res for name in COUNTS for g in ("convolution", "odds")
    )
    return dict(widths=res, passed=passed)


def main(tape, pack, out):
    rel = ROOT / "release.json"
    ensure(not out.exists(), "output exists")
    for f, h in read(rel)["files"].items():
        ensure(sha(ROOT / f) == h, f)
    analytic = controls()
    panels = collect(tape, pack)
    ids = {k: digest([[p, c, i] for p, c, i, v in rows]) for k, rows in panels.items()}
    ensure(ids == read(ROOT / "configs/addresses.json"), "panel drift")
    save(out, dict(release=sha(rel), addresses=ids, controls=analytic, **run(panels)))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
