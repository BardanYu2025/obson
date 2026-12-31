from pathlib import Path
import sys
import numpy as np
from base import sha, read, ROOT, ensure, digest, save


def paired(a, b):
    d = np.array(a) - np.array(b)
    idx = np.random.default_rng(226).integers(0, len(d), (3000, len(d)))
    return dict(gain=float(d.mean()), lower=float(np.quantile(d[idx].mean(1), 0.025)))


def check(folder, seed):
    r = {k: read(folder / f"{seed}-{k}.json") for k in "DTER"}
    for k, v in r.items():
        ensure(
            not v["smoke"]
            and v["seed"] == seed
            and v["arm"] == k
            and v["release"] == sha(ROOT / "release.json")
            and v["steps"] == 1536
            and v["parent"]
            == read(ROOT / "configs/parents.json")[str(seed)]["checkpoint"],
            "run",
        )
        ensure(list(v["trace"]) == ["0", "128", "512", "1024", "1536"], "trace")
    for f in ["data", "simple"]:
        ensure(len({digest(x[f]) for x in r.values()}) == 1, f)
    for f in ["initial", "params"]:
        ensure(len({r[k][f] for k in "DTE"}) == 1, f)
    t = {k: v["trace"]["1536"] for k, v in r.items()}
    m = t["D"]
    init = r["D"]["trace"]["0"]
    a = m["proof"]["16"]
    controls = {k: v["proof"]["16"] for k, v in t.items() if k != "D"}
    controls.update(
        initial=init["proof"]["16"],
        close=r["D"]["simple"]["16"],
        feedback=r["D"]["simple"]["feedback"],
    )
    contrasts = {k: paired(a["rates"], v["rates"]) for k, v in controls.items()}
    match = {
        k: paired(m["match"]["digits"]["both_cases"], m["match"][k]["both_cases"])
        for k in ["price", "increments", "before"]
    }
    match["R"] = paired(
        m["match"]["digits"]["both_cases"], t["R"]["match"]["digits"]["both_cases"]
    )
    covers = [m["proof"][k]["coverage"] for k in ["8", "16", "32"]]
    checks = dict(
        price=all(
            max(g["full_error"], g["roundtrip"], g["dual_error"]) < 1e-4
            and g["condition"] < 10
            for g in r["D"]["trace"].values()
        ),
        staged=covers[0] < covers[1] < covers[2]
        and a["coverage"] - m["omitted"]["coverage"] > 0.10,
        organized=contrasts["initial"]["gain"] > 0.05
        and contrasts["initial"]["lower"] > 0
        and min(a["family"]) >= 0.15,
        stronger=all(
            contrasts[k]["gain"] > 0.02 and contrasts[k]["lower"] > 0
            for k in ["close", "feedback", "R"]
        ),
        transfer=all(x["gain"] > 0.02 and x["lower"] > 0 for x in match.values()),
    )
    return dict(
        seed=seed,
        checks=checks,
        mechanism=all(checks[k] for k in ["price", "staged", "organized", "stronger"]),
        relations=checks["transfer"],
        contrasts=contrasts,
        matching=match,
    )


if __name__ == "__main__":
    rows = [check(Path(sys.argv[1]), s) for s in [873, 874]]
    save(
        Path(sys.argv[2]),
        dict(
            results=rows,
            mechanism=all(v["mechanism"] for v in rows),
            relations=all(v["relations"] for v in rows),
        ),
    )
