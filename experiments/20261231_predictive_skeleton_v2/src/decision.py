"""Locked mechanism screen. Does not load a model or change any outputs."""

from pathlib import Path
import sys
import numpy as np
from base import ROOT, sha, read, save, ensure
from skeleton import ARMS


def safe(b, p):
    limits = {
        k: b[k] <= 1.1 * p[k]
        for k in ("mae", "old", "recent", "p99", "wick_error", "wick_spill")
    }
    limits.update(
        turn=b["turn_recall"] >= p["turn_recall"] - 0.01,
        false=b["false"] <= p["false"] + 0.01,
        legal=b["invalid"] <= p["invalid"] + 0.01,
    )
    return limits


def check(folder, seed):
    parent = folder / f"{seed}-warm.json"
    w = read(parent)
    runs = {k: read(folder / f"{seed}-{k}.json") for k in ARMS}
    for name in ("params", "initial", "parent", "data", "release"):
        ensure(len({r[name] for r in runs.values()}) == 1, name)
    for k, r in runs.items():
        ensure(
            r["seed"] == w["seed"] == seed
            and r["arm"] == k
            and r["release"] == w["release"] == sha(ROOT / "release.json"),
            "identity",
        )
        ensure(
            r["warm"] == sha(parent)
            and r["parent"] == w["parent"]
            and r["weight"] == (0 if k in "PXA" else w["weight"]),
            "warm or weight",
        )
        ensure(set(r["trace"]) == {"0", "64", "256", "512", "1024"}, "budget")
        for row in r["trace"].values():
            mse, x, y = row["decomposed_mse"]
            ensure(abs(mse - x - y) < 1e-5 * max(1, mse), "isometry")
    t = {k: r["trace"]["1024"] for k, r in runs.items()}
    m = t["M"]
    p = t["P"]
    budget = {k: safe(t[k]["price"], p["price"]) for k in ARMS}
    blind = {}
    for width, row in m["masked"].items():
        limit = min([1.0] + [t[k]["masked"][width]["relative_mse"] for k in "PXAL"])
        blind[width] = row["relative_mse"] < 0.95 * limit
    geo = {}
    for name in m["geometry"]:
        q = m["geometry"][name]["whole"]
        controls = {k: t[k]["geometry"][name]["whole"] for k in "PXAL"}
        controls.update({k: m["geometry"][name][k] for k in ["relative", "change"]})
        mat = np.asarray([q["episode"]]) - np.array(
            [a["episode"] for a in controls.values()]
        )
        idx = np.random.default_rng(225).integers(0, 256, (3000, 256))
        lo = np.quantile(mat[:, idx].mean(-1), 0.025, axis=-1)
        geo[name] = dict(
            min_gain=float(mat.mean(1).min()),
            lower=dict(zip(controls, lo.tolist())),
            passed=bool(
                mat.mean(1).min() >= 0.03
                and lo.min() > 0
                and min(q["parallel"], q["opposite"]) > 1 / 3
            ),
        )
    checks = dict(
        price=all(budget["M"].values()),
        exclusive=max(
            m[k]
            for k in [
                "standalone",
                "coefficient_max",
                "hollow_error",
                "residual_max",
                "switch_error",
            ]
        )
        < 1.0e-4,
        useful=m["condition_cost"] > 0.05
        and m["detail_mae"] < 0.95 * t["H"]["detail_mae"],
        complex=min(m["families"][2:]) > 0
        and m["curve_r2"] > t["L"]["curve_r2"] + 0.03,
        blind=sum(blind.values()) >= 2
        and max(r["relative_mse"] for r in m["masked"].values()) <= 1.1,
        transfer=all(x["passed"] for x in geo.values()),
    )
    return dict(
        seed=seed,
        budget=budget,
        blind=blind,
        geometry=geo,
        checks=checks,
        passes=all(checks.values()),
    )


if __name__ == "__main__":
    folder, dst = map(Path, sys.argv[1:])
    ensure(
        read(folder / "arithmetic.json")["release"] == sha(ROOT / "release.json"),
        "arithmetic",
    )
    r = [check(folder, s) for s in (873, 874)]
    save(dst, dict(results=r, meets_screen=all(x["passes"] for x in r), real_updates=0))
