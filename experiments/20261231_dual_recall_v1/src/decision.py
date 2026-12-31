"""Apply the fixed end-of-run screen. All values are computed from saved records."""

import sys
import math
from pathlib import Path
import numpy as np
from base import ROOT, read, save, ensure, sha
from network import ARMS


def compare(x, y):
    """Paired reduction, in units of the reference mean, with its two-SE stress."""
    a, b = map(lambda t: np.asarray(t, dtype=np.float64), (x, y))
    delta = (b - a) / b.mean()
    return [
        float(delta.mean()),
        float(delta.mean() - 2 * delta.std(ddof=1) / math.sqrt(len(delta))),
    ]


def price_pass(trial, control):
    p, c = trial["price"], control["price"]
    ratios = {k: p[k] / c[k] for k in ("mae", "high", "low", "p99", "old", "recent")}
    ratios.update({k: trial[k] / control[k] for k in ("wick_error", "wick_spill")})
    shifts = {k: p[k] - c[k] for k in ("turn_recall", "false")}
    return dict(
        ratios=ratios,
        shifts=shifts,
        ok=bool(
            max(ratios.values()) <= 1.05
            and shifts["turn_recall"] >= -0.01
            and shifts["false"] <= 0.01
        ),
    )


def gain(t, ref, key):
    a, b = t[key]["stored"], ref[key]["stored"]
    d = np.array(a["episode"]) - np.array(b["episode"])
    return dict(
        avg=a["avg"] - b["avg"],
        opposite=a["opposite"] - b["opposite"],
        switch=a["switch"] - b["switch"],
        lower=float(d.mean() - 2 * d.std(ddof=1) / math.sqrt(len(d))),
    )


def assess(r, seed):
    z = r["B"]
    ensure(
        len({x["active"] for k, x in r.items() if k in "CUVB"}) == 1, "matched active"
    )
    for k, o in r.items():
        ensure(
            o["seed"] == seed
            and o["arm"] == k
            and o["release"] == sha(ROOT / "release.json"),
            "identity",
        )
        ensure(
            all(o[f] == z[f] for f in ("initial", "calibration_sha", "data", "params")),
            "unmatched",
        )
        ensure(
            o["start"]["price"] == z["start"]["price"]
            and o["start"]["order"]["stored"] == z["start"]["order"]["stored"],
            "shared start",
        )
        ensure(k in "DER" or o["weights"] == z["weights"], "weights")
        ensure(sorted(map(int, o["trace"])) == list(range(128, 2049, 128)), "steps")
    t = {k: x["trace"]["2048"]["metrics"] for k, x in r.items()}
    for k, a in t.items():
        ensure(a["solo_error"] < 1.0e-4, "standalone")
        ensure(
            a["collision"]["coarse_rule"] == t["D"]["collision"]["coarse_rule"],
            "coarse control",
        )
        for key in ("level", "order", "new", "collision"):
            ensure(
                a[key]["raw"] == t["D"][key]["raw"] and a[key]["truth_rule"] == 1,
                "quiz",
            )
        for key, arms in [("no_up", "DERJCV"), ("no_down", "DERJCU")]:
            if k in arms:
                ensure(
                    a["repair"][key] == a["repair"]["normal"], "inactive intervention"
                )
    p = {k: price_pass(x, t["D"]) for k, x in t.items()}
    base = t["B"]["repair"]["normal"]
    tests = {}
    for q, key, compare_to, ablation in (
        ("bar", "price_by", "CU", "no_down"),
        ("segment", "segment_by", "CV", "no_up"),
    ):
        tests[q] = {
            k: compare(base[key], t[k]["repair"]["normal"][key]) for k in compare_to
        }
        tests[q][ablation] = compare(base[key], t["B"]["repair"][ablation][key])
    correction = all(
        j[0] >= 0.05 and j[1] > 0 for part in tests.values() for j in part.values()
    )
    gaps = {}
    retrieval = True
    for key in ("order", "new"):
        m = t["B"][key]
        gaps[key] = {k: gain(t["B"], t[k], key) for k in "DRJCUV"}
        retrieval = retrieval and all(
            v["avg"] >= 0.03
            and v["opposite"] >= 0
            and v["switch"] >= 0
            and v["lower"] > 0
            for v in gaps[key].values()
        )
        retrieval = retrieval and m["stored"]["avg"] > max(
            m["raw"]["avg"], m["cheap"], m["mean_offset"]
        )
    bounds = {
        key: t["B"][key]["stored"]["avg"] - t["D"][key]["stored"]["avg"]
        for key in ("collision", "level")
    }
    retrieval = (
        retrieval
        and min(bounds.values()) >= -0.02
        and t["B"]["order"]["stored"]["avg"] > z["start"]["order"]["stored"]["avg"]
    )
    better_than_aggregating = {
        k: compare(base["segment_by"], t[k]["stages"][-1]["pooled_by"]) for k in "DR"
    }
    segment = all(j[0] >= 0.05 and j[1] > 0 for j in better_than_aggregating.values())
    return dict(
        seed=seed,
        init=z["initial"],
        data=z["data"],
        calibration=z["calibration_sha"],
        prices=p,
        bidirectional=tests,
        correction_pass=correction,
        vs_pooling=better_than_aggregating,
        segment_pass=segment,
        geometry=gaps,
        secondary=bounds,
        structure_pass=bool(retrieval),
        passed=bool(p["B"]["ok"] and correction and segment and retrieval),
    )


if __name__ == "__main__":
    source, dest = map(Path, sys.argv[1:])
    results = [
        assess({a: read(source / f"{s}-{a}.json") for a in ARMS}, s) for s in [873, 874]
    ]
    ensure(
        results[0]["init"] != results[1]["init"]
        and results[0]["data"] == results[1]["data"],
        "seed comparison",
    )
    save(dest, dict(results=results, passed=all(r["passed"] for r in results)))
