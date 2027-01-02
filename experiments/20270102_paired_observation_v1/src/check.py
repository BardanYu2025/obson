"""Fixed CPU covariance audit, synthetic finite witness only. No market weight execution."""

from pathlib import Path
import sys
import numpy as np
from base import ROOT, read, sha, save, ensure, digest
from windows import collect, episodes, COUNTS
from paired import coords, outer, scores, swaps, mirror_average, moments, estimate
from toy import demonstration


def stats(meta, values, coverage_only=False):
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

    if coverage_only:
        return dict(eligible=enough, stats=detail)

    def pass_all(keys):
        return all(detail[k]["stable"] for k in keys)

    return dict(
        n=len(meta),
        blocks=b,
        effective=eff,
        products=p,
        eligible=enough,
        stats=detail,
        visible=pass_all(["raw_pair", "raw_match", "raw_vote"]),
        ordered=pass_all(["raw_order_pair", "raw_order_match", "raw_order_vote"]),
        beyond_walk=pass_all(
            [
                "raw_order_match",
                "order_walk_match",
                "order_walk_vote",
                "order_walk_pair",
            ]
        ),
        distinct=pass_all(
            [
                "joint_pair",
                "joint_match",
                "joint_vote",
                "excess",
                "joint_local_gap",
                "vs_simple",
                "vs_truncated",
                "vs_fixed",
                "vs_independent",
                "vs_reflection",
                "vs_raw",
                "vs_isotropic",
                "vs_raw_simple",
                "vs_walk",
                "vs_walk_order",
                "vs_raw_order",
            ]
        ),
        chronology=pass_all(
            [
                "ordered_pair",
                "ordered_match",
                "ordered_vote",
                "ordered_excess",
                "ordered_vs_walk_order",
                "ordered_vs_raw_order",
                "ordered_cross_gap",
                "ordered_vs_simple",
                "ordered_vs_fixed",
            ]
        ),
    )


def calc(bars, width, modes, shift, seed):
    x = coords(bars, width, shift)
    mat = moments(x)
    observed = scores(x, modes)

    def nulls(z):
        summary = moments(z)
        return {**scores(z, modes), "matrix": summary["observed"] - summary["cross"]}

    mirrored = mirror_average(bars, width, shift, nulls, seed=seed)
    ids = {k: i for i, k in enumerate(modes)}
    out = {}
    gap = observed["observed"] - observed["cross"]
    null = mirrored["observed"] - mirrored["cross"]
    excess = gap - null
    a, b, _, _ = x
    flat = (
        (np.linalg.norm(a, axis=-1) == 0) | (np.linalg.norm(b, axis=-1) == 0)
    ).mean()
    for name, i in ids.items():
        w = modes[name]
        natural = observed["observed"][:, i]
        ensure(abs(natural.mean() - w @ mat["observed"] @ w) < 1e-10, "moment identity")
        out[name + "_pair"] = natural
        out[name + "_match"] = natural - observed["other"][:, i]
        out[name + "_cross_gap"] = gap[:, i]
        out[name + "_excess"] = excess[:, i]
        out[name + "_vs_mirror"] = natural - mirrored["observed"][:, i]
        out[name + "_odd"] = swaps(x, w)
        out[name + "_vote"] = vote(x, w)
    out["joint_local_gap"] = out["joint_cross_gap"]
    out["excess"] = out["joint_excess"]
    for name in (
        "walk",
        "walk_order",
        "raw_order",
        "raw",
        "raw_simple",
        "independent",
        "reflection",
        "simple",
        "truncated",
        "fixed",
        "local",
        "symmetric",
        "ordered",
    ):
        out["vs_" + name] = out["excess"] - out[name + "_excess"]
    out["vs_isotropic"] = out["excess"] - (
        observed["isotropic"] - mirrored["isotropic"]
    )
    out["ordered_vs_simple"] = out["ordered_excess"] - out["simple_excess"]
    out["ordered_vs_fixed"] = out["ordered_excess"] - out["fixed_excess"]
    for k in ("walk_order", "raw_order"):
        out["ordered_vs_" + k] = out["ordered_excess"] - out[k + "_excess"]
    for k in ("match", "vote", "pair"):
        out["order_walk_" + k] = out["raw_order_" + k] - out["walk_order_" + k]
    # Analytic upper bound, no direction selected on test and no score replacement.
    matrix = mat["observed"] - mat["cross"] - mirrored["matrix"]
    for k, w in modes.items():
        ensure(
            abs(w @ matrix @ w - out[k + "_excess"].mean()) < 1e-10, "contrast matrix"
        )
    ensure(
        abs(
            np.trace(matrix) / 25
            - (observed["isotropic"] - mirrored["isotropic"]).mean()
        )
        < 1e-10,
        "isotropic",
    )
    geometry = dict(
        raw=mat["observed"].tolist(),
        cross=mat["cross"].tolist(),
        mirrored_gap=mirrored["matrix"].tolist(),
        ceiling=float(np.linalg.eigvalsh(matrix)[-1]),
    )
    return out, float(flat), geometry


def vote(x, w):
    a, b, c, d = x
    # Swap two date identities, exact symmetry and no preferential candidate.
    s = outer(a, b) @ w
    t = outer(c, d) @ w
    q = (s[:, 0] - s[:, 1]) * (t[:, 0] - t[:, 1])
    return np.sign(q) * (np.abs(q) > 1e-12)


def reference(rows):
    meta, bars, ref = episodes(rows, 4)
    x = coords(bars, 4, 0)
    m = moments(x)
    mirror = mirror_average(bars, 4, 0, moments)
    modes, desc = estimate(m, mirror)
    ref["matrix"] = desc
    ref["covariances"] = {
        k: {j: u.tolist() for j, u in v.items()}
        for k, v in [("original", m), ("reflected", mirror)]
    }
    ref["eligible"] = stats(meta, {"support": np.ones(len(meta))}, coverage_only=True)[
        "eligible"
    ]
    ensure(ref["eligible"], "no calibration support")
    return modes, ref


def audit(rows, width, modes, ref, seed):
    meta, bars, sample = episodes(rows, width)
    ensure(ref["last"] + 1 < sample["first"], "cut")
    values, flat, geometry = calc(bars, width, modes, 1, seed)
    summary = stats(meta, values)
    # Report both quiet and active halves without filtering any price prior to scoring.
    g = bars[:, :, :, 1] - bars[:, :, :, 2]
    total = g.sum(axis=2) + abs(bars[:, :, 1:, 0] - bars[:, :, :-1, 3]).sum(axis=2)
    within = np.zeros(len(meta), dtype=bool)
    for i in np.unique(meta[:, 0]):
        ix = meta[:, 0] == i
        magnitude = total[ix].sum(1)
        within[ix] = magnitude <= np.median(magnitude)
    summary["diagnostic"] = {
        k: dict(
            n=int(i.sum()),
            means={
                f: float(v[i].mean())
                for f, v in values.items()
                if f
                in (
                    "raw_vote",
                    "raw_order_vote",
                    "walk_order_vote",
                    "ordered_vote",
                    "joint_vote",
                    "excess",
                    "ordered_excess",
                )
            }
            if i.any()
            else {},
        )
        for k, i in [("lower", within), ("higher", ~within)]
    }
    summary.update(sample=sample, flat=flat, geometry=geometry)
    return summary


def main(tape, pack, out):
    rel = ROOT / "release.json"
    ensure(not out.exists(), "fresh output")
    for f, h in read(rel)["files"].items():
        ensure(sha(ROOT / f) == h, f)
    synthetic = [demonstration(i) for i in (873, 874)]
    print("Synthetic controls completed", flush=True)
    panels = collect(tape, pack)
    ids = {k: digest([[p, c, i] for p, c, i, v in g]) for k, g in panels.items()}
    ensure(ids == read(ROOT / "configs/addresses.json"), "addresses")
    modes, ref = reference(panels["early"])
    print("Early pairs", ref["n"], flush=True)
    later = {}
    for j, k in enumerate(COUNTS):
        for w in (4, 6):
            result = audit(panels[k], w, modes, ref, 25020 + 10 * j + w)
            later[f"{k}_{12 * w}"] = result
            print(
                k,
                w * 12,
                result["n"],
                result["eligible"],
                result["visible"],
                result["ordered"],
                result["distinct"],
                flush=True,
            )
    gates = {
        key: all(q[key] for q in later.values())
        for key in (
            "eligible",
            "visible",
            "ordered",
            "beyond_walk",
            "distinct",
            "chronology",
        )
    }
    save(
        out,
        dict(
            release=sha(rel),
            addresses=ids,
            artificial=synthetic,
            early=ref,
            panels=later,
            gates=gates,
        ),
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
