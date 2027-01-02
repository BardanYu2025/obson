"""No model training. Repeated training split exclusively."""

from pathlib import Path
import sys
import hashlib
import numpy as np
from windows import collect, pieces, LEVELS, WIDTHS, COUNTS
from base import ROOT, ensure, read, save, digest, sha
from margins import sums, book, effects, inner, delta, mean, project
from checks import controls


def stamp(meta):
    return hashlib.sha256(meta.astype("<i8").tobytes()).hexdigest()


def prepare(rows, w):
    m, y, wn, wf, info = pieces(rows, w)
    a = np.bincount(m[:, 2], weights=wn, minlength=LEVELS)
    b = np.bincount(m[:, 2], weights=wf, minlength=LEVELS)
    ensure(
        np.allclose(a, b) and np.allclose(a, np.rint(a)) and len(a) == LEVELS,
        "context balance",
    )
    info["context_mass"] = np.rint(a).astype(int).tolist()
    info["hash"] = stamp(m)
    info["source_bytes"] = hashlib.sha256(y.astype("<i8").tobytes()).hexdigest()
    return (m, y, wn, wf), info


def index(data, support):
    # A change of index, never of the selected rows. Forbid any extrapolation.
    m, y, wn, wf = data
    new = np.searchsorted(support, m[:, 2])
    ensure(
        np.all(new < len(support)) and np.array_equal(support[new], m[:, 2]),
        "missing early stratum required",
    )
    out = m.copy()
    out[:, 2] = new
    return out, y, wn, wf


def ref(data, levels):
    m, y, wn, wf = data
    tables = {}
    details = {}
    for label, side, v in [("near", 3, wn), ("far", 4, wf)]:
        cnt = sums(m, y, v, side, levels)
        tab = tables[label] = book(cnt)
        details[label] = dict(
            min_cell=float(cnt.sum(-1).min()),
            raw_order_energy=inner(
                delta(mean(cnt)) - project(delta(mean(cnt))),
                delta(mean(cnt)) - project(delta(mean(cnt))),
            ).tolist(),
            energy=inner(delta(tab[0]), delta(tab[0])).tolist(),
            odds_energy=inner(delta(tab[1]), delta(tab[1])).tolist(),
        )
    return tables, details


def assess(data, models, info, w):
    m, y, wn, wf = data
    near = effects(m, y, 3, models["near"])
    far = effects(m, y, 4, models["far"])
    vals = {k: v * wn for k, v in near.items()}
    vals.update({"far_" + k: v * wf for k, v in far.items()})
    for k in (
        "order",
        "inside",
        "all",
        "bag",
        "sum_all",
        "sum_order",
        "sum_inside",
        "single_left",
        "single_right",
    ):
        vals[k + "_over_far"] = vals[k] - vals["far_" + k]
    _, t = np.unique(m[:, 1], return_inverse=True)
    _, p = np.unique(m[:, 0], return_inverse=True)
    n = np.bincount(t, weights=wn)
    ensure(np.allclose(n, np.bincount(t, weights=wf)), "common totals")
    total = n.sum()
    ensure(abs(total - info["matched"]) < 1.0e-6, "rectangle mass")
    eff = total * total / (n @ n)
    draw = np.random.default_rng(117).integers(0, len(n), size=(4096, len(n)))
    denom = n[draw].sum(1)
    b = len(n)
    k = int(p.max() + 1)
    support = bool(
        b >= 16 and eff >= 16 and k >= 4 and total >= 500 and info["rectangles"] >= 100
    )

    def report(v):
        u = np.bincount(t, weights=v)
        f = np.bincount(p, weights=v)
        value = u.sum()
        lo, hi = np.quantile(u[draw].sum(1) / denom, [0.025, 0.975])
        good = int((u > 0).sum())
        pos = int((f > 0).sum())
        stable = (
            support
            and lo > 0
            and 2 * good > b
            and 2 * pos > k
            and value > max(u.max(), f.max())
        )
        return dict(
            gain=float(value / total),
            interval=[float(lo), float(hi)],
            positive_blocks=good,
            positive_products=pos,
            stable=bool(stable),
        )

    stat = {name: report(a) for name, a in vals.items()}
    ensure(
        abs(stat["all"]["gain"] - stat["order"]["gain"] - stat["bag"]["gain"]) < 1e-11,
        "decomposition",
    )
    core = [
        "all",
        "all_over_odds",
        "log_odds",
        "log_background",
        "log_left",
        "log_right",
    ]
    boundary = ["order", "order_over_odds", "order_over_far"]
    deep = ["inside", "inside_over_odds", "inside_over_far"]

    def ok(items):
        return all(stat[name]["stable"] for name in items)

    two = [
        "sum_order",
        "sum_order_over_far",
        "sum_inside",
        "sum_inside_over_far",
        "single_left",
        "single_right",
    ]
    return dict(
        additive_order=w >= 4 and ok(two),
        **info,
        blocks=b,
        effective=float(eff),
        products_used=k,
        support=support,
        stats=stat,
        marginal=ok(core),
        ordered=w >= 4 and ok(core + boundary),
        interior=w >= 4 and ok(core + boundary + deep),
    )


def study(panels):
    scales = {}
    for w in WIDTHS:
        data, info = prepare(panels["early"], w)
        support = np.flatnonzero(info["context_mass"])
        tab, prior = ref(index(data, support), len(support))
        info["table_labels"] = support.tolist()
        item = scales[str(w)] = dict(early=info, prior=prior)
        del data
        for label in COUNTS:
            data, info = prepare(panels[label], w)
            v = item[label] = assess(index(data, support), tab, info, w)
            print(
                w,
                label,
                v["used"],
                v["support"],
                v["marginal"],
                v["ordered"],
                v["interior"],
                flush=True,
            )
            del data
    tests = {
        level: all(scales[s][panel][level] for s in ("4", "8") for panel in COUNTS)
        for level in ("marginal", "ordered", "interior", "additive_order")
    }
    return dict(
        scales=scales,
        tests=tests,
        complete_early_grid=all(
            len(v["early"]["table_labels"]) == LEVELS for v in scales.values()
        ),
        promotion=False,
    )


def main(tape, pack, out):
    ensure(not out.exists(), "output exists")
    rel = ROOT / "release.json"
    for f, h in read(rel)["files"].items():
        ensure(sha(ROOT / f) == h, f)
    artificial = controls()
    panels = collect(tape, pack)
    ids = {k: digest([[p, c, i] for p, c, i, v in rows]) for k, rows in panels.items()}
    ensure(ids == read(ROOT / "configs/addresses.json"), "address mismatch")
    save(
        out,
        dict(release=sha(rel), addresses=ids, synthetic=artificial, **study(panels)),
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
