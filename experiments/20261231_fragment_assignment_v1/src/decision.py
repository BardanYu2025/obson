from base import ROOT, ensure, read, save, sha
import numpy as np
from pathlib import Path
import sys


def main(folder, path):
    release = sha(ROOT / "release.json")
    for f, h in read(ROOT / "release.json")["files"].items():
        ensure(sha(ROOT / f) == h, f)
    market = read(folder / "market.json")
    ensure(market["release"] == release, "inputs")
    support = all(
        t["usable"] >= 200 and t["effective"] >= 12
        for panel in market["panels"].values()
        for t in panel["cases"].values()
    )
    out = {}
    for seed in [873, 874]:
        allr = {k: read(folder / f"{seed}-{k}.json") for k in "APSR"}
        ensure(len({(v["initial"], v["data"]) for v in allr.values()}) == 1, "starts")
        ensure(
            all(
                r["release"] == release
                and r["arm"] == k
                and r["seed"] == seed
                and (k == "R" or r["curve"][-1][0] == 1024)
                for k, r in allr.items()
            ),
            "identity",
        )
        a = allr["A"]["out"]
        cases = ["turn", "wick", "chop", "fixed_turn", "fixed_chop"]
        for c in cases:
            for field in ["parent", "quote", "bag", "moment", "square", "close"]:
                ensure(
                    all(v["out"][c][field] == a[c][field] for v in allr.values()), field
                )
            ensure(a[c]["bag"]["rate"] == 0.5, "unordered")
            if c.startswith("fixed_") or c == "wick":
                ensure(a[c]["level"]["rate"] == 0.5, "level")
        gates = dict(
            price=all(q["max"] <= 0.001 and q["means"][2] <= 0.001 for q in a.values()),
            response=all(
                a[c]["localized"][2] >= a[c]["localized"][0] - 0.005
                and a[c]["localized"][3] <= a[c]["localized"][1] + 0.005
                for c in cases
            ),
        )
        risks = {
            k: float(np.mean(v["out"]["ordinary"]["objective"]))
            for k, v in allr.items()
        }
        gates["assignment"] = risks["A"] < min(risks["P"], risks["S"], np.log(2)) - 0.01
        for c in cases:
            a0 = a[c]["read"]["rate"]
            others = [allr[k]["out"][c]["read"]["rate"] for k in "PSR"]
            gates[c] = a0 >= 0.70 and a0 >= max(others) - 0.03
        avg = {
            k: np.mean([v["out"][c]["read"]["block_rates"] for c in cases], 0)
            for k, v in allr.items()
        }
        g = np.random.default_rng(2444).integers(16, size=(4096, 16))
        gain = {
            k: float(np.quantile((avg["A"] - avg[k])[g].mean(1), 0.025)) for k in "PSR"
        }
        gates["increment"] = (
            min(gain.values()) > 0
            and min((avg["A"] - avg[k]).mean() for k in "PSR") >= 0.05
        )
        out[str(seed)] = dict(
            gates={k: bool(v) for k, v in gates.items()}, costs=risks, lower=gain
        )
    save(
        path,
        dict(
            seeds=out,
            release=release,
            support=support,
            mechanism=bool(
                support and all(all(v["gates"].values()) for v in out.values())
            ),
        ),
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
