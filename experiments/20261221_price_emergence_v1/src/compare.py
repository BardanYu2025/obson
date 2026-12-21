"""Paired, conditional on seeds and calibration. Never select a checkpoint."""

import json
import sys
from pathlib import Path
import numpy as np
from .data import CFG


def boot(v):
    out = {}
    for n in sorted(set(map(len, v.values()))):
        keys = [k for k, t in v.items() if len(t) == n]
        x = np.stack([v[k] for k in keys], 1)
        rng = np.random.default_rng(902112 + n)
        # Each column uses the same draws for the same questions.
        hist = []
        for _ in range(100):
            weights = np.stack(
                [np.bincount(r, minlength=n) for r in rng.integers(0, n, (100, n))]
            )
            hist.append((weights @ x) / n)
        bounds = np.quantile(np.vstack(hist), [0.005, 0.995], axis=0)
        for i, k in enumerate(keys):
            out[k] = [float(x[:, i].mean()), *bounds[:, i].tolist()]
    return out


def summarize(folder, seed):
    states = json.loads((folder / f"seed-{seed}.json").read_text())
    rows = np.load(folder / f"seed-{seed}.npz", allow_pickle=False)
    assert [s["arm"] for s in states] == CFG["arms"]
    assert (
        len({s["stream"] for s in states}) == len({s["initial"] for s in states}) == 1
    )
    for j, s in enumerate(states):
        assert s["steps"] == CFG["steps"]
        assert np.all(np.isfinite(rows[s["arm"] + "_train"]))
        for k, t in s["curve"][str(s["steps"])].items():
            assert abs(rows[s["arm"] + "_" + k].mean() - t) < 1e-6
        for g in s["gradient"].values():
            assert (np.array(g["norm"][j + 1 :]) == 0).all()
    r = {}
    for arm in ["initial", *CFG["arms"]]:
        for k in [
            "cos_signed",
            "cos_vol",
            "linear_signed",
            "linear_vol",
            "hidden",
            "trend",
            "power",
        ]:
            r[arm + "/" + k] = rows[arm + "_" + k].astype(float)
        for k in ["signed", "vol"]:
            r[arm + "/aligned_" + k] = (
                r[arm + "/linear_" + k] - rows[arm + "_wrong_" + k]
            )
            r[arm + "/vs_rule_" + k] = (
                r[arm + "/linear_" + k] - rows[arm + "_rule_" + k]
            )
        r[arm + "/mask_advantage"] = np.mean(
            [
                rows[arm + "_swapped_" + str(w)] - rows[arm + "_pin_" + str(w)]
                for w in CFG["widths"]
            ],
            0,
        ).astype(float)
        r[arm + "/vs_visible"] = r[arm + "/hidden"] - rows[arm + "_hidden_rule"]
        assert np.array_equal(rows["initial_clash"], rows[arm + "_clash"])
        u = rows[arm + "_clash"] > 0
        assert np.all(r[arm + "/cos_signed"][u] + r[arm + "/cos_vol"][u] == 1)
        for k in ["cos", "linear"]:
            r[arm + "/" + k + "_both"] = (
                (r[arm + "/" + k + "_signed"] == 1) & (r[arm + "/" + k + "_vol"] == 1)
            ).astype(float)
            r[arm + "/" + k + "_conflict_both"] = r[arm + "/" + k + "_both"][u]
    comparisons = [
        ("rebuild", "initial"),
        ("edge", "rebuild"),
        ("context", "edge"),
        ("context", "initial"),
        ("context", "rebuild"),
        ("contrast", "context"),
        ("contrast", "initial"),
    ]
    for u, v in comparisons:
        for k in [
            "cos_signed",
            "cos_vol",
            "linear_signed",
            "linear_vol",
            "hidden",
            "trend",
            "power",
            "linear_both",
            "mask_advantage",
        ]:
            r[u + "-" + v + "/" + k] = r[u + "/" + k] - r[v + "/" + k]
    return boot(r)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    output = {s: summarize(folder, s) for s in CFG["seeds"]}
    with (folder / "intervals.json").open("x") as f:
        json.dump(output, f, indent=2, allow_nan=False)
        f.write("\n")
