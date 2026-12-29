"""One predeclared pooled estimate per law and seed; no selection."""

import sys
from pathlib import Path
import json
import numpy as np
from checks import seal, sha, ensure, ROOT


def protect_three(before, after):
    ensure(len(before) == len(after) == 3, "joint vector")
    return all(b >= max(0.95, a - 0.01) for a, b in zip(before, after, strict=True))


def decide(seed, source, parent):
    folder = source / str(seed)
    stats = json.loads((folder / "results.json").read_text())
    ensure(
        stats["release"] == parent and sha(folder / "scores.npz") == stats["scores"],
        "evidence",
    )
    g = np.random.default_rng(seed + 90000)
    arrays = np.load(folder / "scores.npz")
    ref = ["native", "fixed", "ordered", "mismatch", "separate", "raw", "raw_joint"]
    arms = ["joint"] + ref
    output = {}
    for r in ["walk", "shock"]:
        row = {}
        counts = []
        boot = []
        wins = []
        for task in ["bow", "matched", "bow_cos", "extrema", "extrema_cos", "global"]:
            byscale = []
            for n in [12, 24, 28]:
                y = np.stack([arrays[f"{r}_{n}_{task}_{a}"] for a in arms], 1)
                ok = np.isfinite(y)
                ensure((ok == ok[:, 0:1]).all(), "pairing")
                y = y[ok[:, 0]]
                byscale.append(y.mean(0))
                if task == "bow":
                    counts.append(len(y))
                    wins.append(y[:, 0].mean())
                    idx = g.integers(0, len(y), (2048, len(y)))
                    boot.append(
                        np.concatenate(
                            [y[ix].mean(1) for ix in np.array_split(idx, 32)]
                        )
                    )
            row[task] = {
                a: v.tolist() for a, v in zip(arms, np.array(byscale).T, strict=True)
            }
        draws = np.mean(boot, axis=0)
        ci = np.quantile(draws[:, :1] - draws[:, 1:], [0.025, 0.975], axis=0).T
        row["intervals"] = dict(zip(ref, ci.tolist(), strict=True))
        row["counts"] = counts
        p = stats["prices"][r]
        a, b = p["original"], p["joint"]
        protect = bool(
            b["relative"] < 1.0e-5
            and all(v <= 1.05 * u for u, v in zip(a["mae"], b["mae"], strict=True))
            and protect_three(a["joint"], b["joint"])
            and b["recall"] >= a["recall"] - 0.01
            and b["false"] <= a["false"] + 0.01
        )
        row["pass"] = {
            "price": protect,
            "n": min(counts) >= 2000,
            "accuracy": bool(np.mean(wins) >= 0.55 and min(wins) > 0.5),
            "transfer": all(
                np.mean(wins) - np.mean(row["bow"][k]) >= 0.02
                and row["intervals"][k][0] > 0
                for k in ref[:5]
            ),
            "whole": bool(
                np.mean(row["global"]["joint"])
                >= np.mean(row["global"]["native"]) - 0.02
            ),
        }
        output[r] = row
    return output


if __name__ == "__main__":
    seal()
    source = Path(sys.argv[1])
    spec = json.loads((ROOT / "configs/inputs.json").read_text())
    for f, digest in spec["files"].items():
        ensure(sha(source / f) == digest, f)
    parent = spec["release"]
    d = {str(k): decide(k, source, parent) for k in [1811, 1812]}
    market = json.loads((ROOT / "runs/market.json").read_text())
    ensure(market["release"] == parent, "identity")
    d["market"] = market
    d["eligible"] = (
        all(all(v["pass"].values()) for k in ["1811", "1812"] for v in d[k].values())
        and market["1024"]["n"] >= 5000
        and market["1024"]["products"] >= 20
    )
    print(json.dumps(d, indent=2, allow_nan=False))
