"""Locked readiness assessment. No sample, threshold or arm selection."""

from pathlib import Path
import sys
from base import ROOT, read, save, ensure, sha


def check(folder):
    for f, h in read(ROOT / "release.json")["files"].items():
        ensure(sha(ROOT / f) == h, f)
    release = sha(ROOT / "release.json")
    market = read(folder / "market.json")
    ensure(market["release"] == release, "market")
    out = dict(release=release, support=market["support"], seeds={})
    for seed in [873, 874]:
        r = {a: read(folder / f"{seed}-{a}.json") for a in "PIA"}
        for k in ("data", "initial", "raw"):
            ensure(r["P"][k] == r["I"][k] == r["A"][k], k)
        ensure(r["P"]["parameters"] == r["A"]["parameters"], "same discovered law")
        ensure(
            all(
                x["arm"] == a
                and x["seed"] == seed
                and x["release"] == release
                and x["curve"][-1][0] == 1024
                for a, x in r.items()
            ),
            "runs",
        )
        z = r["A"]["z"]
        v = r["A"]["audit"]
        maxdrift = max(x["maxima"][2] for x in v.values())
        maxloss = max(x["means"][4] for x in v.values())
        gain = v["ordinary"]["bits_over_iid_state"]
        gates = dict(
            price=maxdrift <= 0.001 and maxloss <= 0.001 and r["A"]["orth"] <= 1e-5,
            isolated=r["A"]["impulse"]["half"][1]
            >= r["A"]["impulse"]["half"][0] - 0.005,
            law=gain > 0.1 and v["null"]["bits_over_iid_state"] <= 0.1,
            single=z["turn"] >= 0.8
            and max(z["false_stable"], z["false_noise"], z["false_wick"]) <= 0.10,
            background=z["four"] >= 0.65,
            increment=z["four"] >= max(r[k]["z"]["four"] for k in "IP") + 0.05,
            readable=v["ordinary"]["tv"] <= 0.2,
        )
        out["seeds"][str(seed)] = dict(gates=gates, maxdrift=maxdrift, maxloss=maxloss)
    out["bounded_gpu"] = out["support"] and all(
        all(v["gates"].values()) for v in out["seeds"].values()
    )
    return out


if __name__ == "__main__":
    save(Path(sys.argv[2]), check(Path(sys.argv[1])))
