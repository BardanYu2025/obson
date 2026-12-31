"""Fixed screen. No market data or model calls."""

from base import read, save, ensure, digest

ARMS = "PSBUJ"
from pathlib import Path
import numpy as np
import sys


PARENT = "dfb965ecbe1884bced921f09c876a22d72791b270c1f397f56055c6c656cb288"


def decision(r):
    for k in ("initial", "parent_data", "parent", "data", "calibration_sha", "params"):
        ensure(len({x[k] for x in r.values()}) == 1, k)
    ensure(len({digest(x["prior"]) for x in r.values()}) == 1, "initial evaluation")
    t = {k: x["trace"]["1024"] for k, x in r.items()}
    b = t["B"]
    others = [t[k] for k in "PSU"]
    results = {}
    sim = b["twins"]["record"]["direct"]
    results["observed"] = (
        min(sim["same"], sim["reverse"]) >= 0.5
        and sim["avg"]
        >= max(x["twins"]["record"]["direct"]["avg"] for x in others) + 0.05
    )
    pair = {}
    for name in ["new", "level"]:
        score = b["metrics"][name]
        s = score["stored"]
        learned = max(x["metrics"][name]["stored"]["avg"] for x in others)
        baseline = max(
            score["raw"]["avg"],
            score["cheap"] if name == "new" else 0.0,
            score["raw_abs"],
            score["body"],
            score["net_move"],
            score["trend"],
        )
        diffs = {
            k: np.array(s["episode"])
            - np.array(t[k]["metrics"][name]["stored"]["episode"])
            for k in "PSU"
        }
        g = np.random.default_rng(710381)
        ids = g.integers(0, 256, (3000, 256))
        lower = {k: float(np.quantile(v[ids].mean(1), 0.025)) for k, v in diffs.items()}
        pair[name] = dict(
            avg=s["avg"],
            same=s["parallel"],
            opposite=s["opposite"],
            simple=baseline,
            learned=learned,
            lower=lower,
        )
        results[name] = (
            min(s["parallel"], s["opposite"]) > 1 / 3
            and s["avg"] >= max(baseline, learned) + 0.03
            and min(lower.values()) > 0
        )
    p = t["P"]["metrics"]
    v = b["metrics"]
    ratios = {k: v["price"][k] / p["price"][k] for k in ("mae", "old", "recent", "p99")}
    ratios.update({k: v[k] / p[k] for k in ("wick_error", "wick_spill")})
    results["retained"] = (
        max(ratios.values()) <= 1.10
        and v["price"]["turn_recall"] >= p["price"]["turn_recall"] - 0.01
        and v["price"]["false"] <= p["price"]["false"] + 0.01
    )
    return dict(
        seed=r["P"]["seed"],
        parent=r["P"]["parent"],
        data=r["P"]["data"],
        checks=results,
        ratios=ratios,
        transfer=pair,
        passed=all(results.values()),
    )


def main(src, dst):
    report = []
    for seed in (873, 874):
        r = {k: read(src / f"{seed}-{k}.json") for k in ARMS}
        for k, v in r.items():
            ensure(
                v["arm"] == k and v["seed"] == seed and v["release"] == PARENT,
                "wrong run",
            )
            ensure(
                digest(v["calibration"]) == v["calibration_sha"]
                and v["weight"] == v["calibration"]["weights"][k],
                "weight",
            )
        report.append(decision(r))
    ensure(report[0]["data"] == report[1]["data"], "samples differ")
    save(dst, dict(passed=all(x["passed"] for x in report), results=report))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
