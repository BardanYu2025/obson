"""Same observed candle, disjoint paths, conditional assignment in the historical training split."""

from pathlib import Path
import sys
import numpy as np
from base import ROOT, read, sha, save, ensure, digest
from windows import collect, matched, COUNTS
from geometry import parts, references, apply, gain, evaluate, moment, geometry_scores
from identity import controls


def activity(a, inner):
    if inner:
        n = a.shape[2] // 5
        a = a[:, :, n:-n]
    h = a[:, :, :, 1] - a[:, :, :, 2]
    gap = abs(a[:, :, 1:, 0] - a[:, :, :-1, 3])
    total = h.sum(2) + gap.sum(2)
    return np.sign(total[:, 0] - total[:, 1]).astype(float)


def get(rows, w):
    key, x, y, d = matched(rows, w)
    d["unique_blocks"] = len(np.unique(key[:, 2]))
    d["unique_products"] = len(np.unique(key[:, 0]))
    d["first"] = int(key[:, 2].min())
    d["last"] = int(key[:, 2].max())
    return (key, x, y), d


def features(block, inner):
    k, x, y = block
    f = parts(x, y, k[:, 4] + k[:, 5], inner)
    return f, activity(x, inner) * activity(y, inner)


def early(block, inner):
    f, t = features(block, inner)
    ref = references(f)
    staged = apply(ref, f)
    ensure(
        staged["simple"].mean() >= -1e-12
        and staged["position_add"].mean() >= -1e-12
        and staged["extra"].mean() >= -1e-12,
        "analytic lower bound",
    )
    p, q, j = f
    s = evaluate(ref[0], p) + evaluate(ref[2], q)
    # Same dimensionality as the final contribution. Randomise only the correspondence.
    flips = np.random.default_rng(24901).choice([-1, 1], size=len(t))
    noise = moment((j[0], j[1] * flips[:, None]), s * flips)
    detail = dict(
        in_sample={k: float(v.mean()) for k, v in staged.items()},
        travel=float(t.mean()),
        reference_norms=[float(np.linalg.norm(m)) for m in ref],
    )
    return (ref, noise, float(t.mean())), detail


def stats(meta, values):
    _, blocks = np.unique(meta[:, 2], return_inverse=True)
    _, products = np.unique(meta[:, 0], return_inverse=True)
    num = np.bincount(blocks)
    b = len(num)
    p = int(products.max() + 1)
    eff = float(num.sum() ** 2 / (num @ num))
    enough = len(meta) >= 500 and b >= 16 and eff >= 16 and p >= 4
    draw = np.random.default_rng(117).integers(0, b, (4096, b))
    den = num[draw].sum(1)

    def measure(v):
        ensure(len(v) == len(meta) and np.isfinite(v).all(), "values")
        by = np.bincount(blocks, weights=v)
        pr = np.bincount(products, weights=v)
        lo, hi = np.quantile(by[draw].sum(1) / den, [0.025, 0.975])
        pos, good = int((by > 0).sum()), int((pr > 0).sum())
        return dict(
            mean=float(v.mean()),
            interval=[float(lo), float(hi)],
            product_mean=float((pr / np.bincount(products)).mean()),
            block_mean=float((by / num).mean()),
            pos_blocks=pos,
            pos_products=good,
            stable=bool(
                enough
                and lo > 0
                and 2 * pos > b
                and 2 * good > p
                and v.sum() > max(by.max(), pr.max())
            ),
        )

    detail = {k: measure(v) for k, v in values.items()}

    def passed(*names):
        return all(detail[k]["stable"] for k in names)

    return dict(
        stats=detail,
        n=len(meta),
        blocks=b,
        products=p,
        effective=eff,
        support=enough,
        activity=passed("travel", "concordance"),
        simple=passed("simple"),
        position=passed("position", "position_add", "position_control"),
        joint=passed("all", "extra", "vs_repeat", "vs_base", "vs_shuffle"),
    )


def assess(refs, block, inner):
    ref, noise, bias = refs
    f, t = features(block, inner)
    out = apply(ref, f)
    out.update(geometry_scores(ref, f))
    first = evaluate(ref[0], f[0]) + evaluate(ref[2], f[1])
    placebo = gain(first + evaluate(noise, f[2]))
    out.update(
        shuffled=placebo,
        vs_shuffle=out["all"] - placebo,
        travel=gain(2 * bias * t),
        concordance=t,
        travel_ties=(t == 0).astype(float),
    )
    key, x, y = block
    if inner:
        width = x.shape[2] // 5
        x, y = (z[:, :, width:-width] for z in (x, y))

    # Equality up to open shift makes a tie mandatory for translation invariant scores.
    def equal(a):
        z = a - a[:, :, :1, :1]
        return (z[:, 0] == z[:, 1]).all((1, 2))

    ties = equal(x) | equal(y)
    ensure(not (ties & (out["ties"] == 0)).any(), "false tie resolution")
    detail = stats(key, out)
    detail["offset_ties"] = int(ties.sum())
    detail["ceiling"] = 1.0 - ties.mean().item() / 2
    return detail


def run(panels, w):
    a, sample = get(panels["early"], w)
    base, prior = early(a, False)
    inside, sub = early(a, True)
    del a
    res = dict(early=sample, reference=dict(full=prior, inner=sub))
    for name in COUNTS:
        market, d = get(panels[name], w)
        ensure(sample["last"] < d["first"] - 1, "split separation")
        u = res[name] = dict(
            sample=d,
            full=assess(base, market, False),
            inner=assess(inside, market, True),
        )
        print(
            w,
            name,
            d["pairs"],
            u["full"]["support"],
            u["full"]["activity"],
            u["full"]["position"],
            u["full"]["joint"],
            flush=True,
        )
        del market
    return res


def main(tape, pack, out):
    rel = ROOT / "release.json"
    ensure(not out.exists(), "fresh output required")
    for f, h in read(rel)["files"].items():
        ensure(sha(ROOT / f) == h, f)
    synthetic = controls()
    panels = collect(tape, pack)
    ids = {k: digest([[p, c, i] for p, c, i, v in rows]) for k, rows in panels.items()}
    ensure(ids == read(ROOT / "configs/addresses.json"), "addresses")
    rows = {str(w): run(panels, w) for w in (5, 15)}
    checks = {
        g: all(
            item[panel][region][g]
            for item in rows.values()
            for panel in COUNTS
            for region in ("full", "inner")
        )
        for g in ("activity", "simple", "position", "joint")
    }
    save(
        out,
        dict(
            release=sha(rel),
            addresses=ids,
            artificial=synthetic,
            widths=rows,
            checks=checks,
        ),
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
