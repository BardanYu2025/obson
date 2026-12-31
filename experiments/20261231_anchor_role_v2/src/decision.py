"""Closed decisions for utility, intervention, stability and held-out use."""

import sys
from pathlib import Path
import numpy as np
from base import ROOT, read, save, ensure, sha


def decide(d):
    info = read(ROOT / "configs/inputs.json")
    release = info["release"]
    for f,x in info["files"].items():
        ensure(sha(d/f)==x,"result digest")
    for f, x in read(ROOT / "release.json")["files"].items():
        ensure(sha(ROOT / f) == x, "release")
    market = read(d / "market.json")
    ensure(market["release"] == release, "panel")
    panels = {}
    for k, y in market["panels"].items():
        for scope, v in y.items():
            panels[k + "_" + scope] = bool(
                v["effective"] >= 12
                and v["count"] >= 100
                and min(v["interval"][0]) > 0
                and min(v["difference"][:2]) >= 0.03
                and min(v["difference"][2:]) >= 0.03
            )
    decisions = {}
    for seed in (873, 874):
        records = {k: read(d / f"{seed}-{k}.json") for k in "PUET"}
        scores = {k: r["scores"] for k, r in records.items()}
        for k, r in records.items():
            ensure(
                r["arm"] == k
                and r["release"] == release
                and r["seed"] == seed
                and r["parent"]
                == read(ROOT / "configs/parents.json")[str(seed)]["checkpoint"],
                "run",
            )
            ensure(
                list(r["curve"]) == ["0", "128", "512", "1024", "1536", "2048"], "steps"
            )
            for name in ("address", "decoder"):
                ensure(scores[k][name] == scores["P"][name], "common price check")
        for key in ("parameters", "init", "identity"):
            ensure(all(r[key] == records["P"][key] for r in records.values()), key)
        s = scores["T"]
        pairs = s["paired"]
        keep = all(
            z["precision"][2] <= 0.001 and z["precision"][1] <= 0.001
            for r in records.values()
            for z in [*r["curve"].values(), r["scores"]]
        )
        den = np.array(s["per_use"]["oracle"])[:, :2]
        delta = {}
        weight = np.random.default_rng(300180).multinomial(
            512, np.full(512, 1 / 512), 4000
        )

        def boot(x):
            return weight @ x.reshape(512, 4, -1).sum(1)

        def panel(x, t):
            gain = x.sum(0) / t.sum(0)
            samples = boot(x) / boot(t)
            lo, hi = np.quantile(samples, [0.025, 0.975], axis=0)
            return dict(gain=gain.tolist(), low=lo.tolist(), high=hi.tolist())

        for key, z in [
            ("P", scores["P"]),
            ("U", scores["U"]),
            ("E", scores["E"]),
            ("uniform", s),
            ("address", s),
            ("decoder", s),
        ]:
            method = "model" if key in "PUE" else key
            y = np.asarray(z[method]["errors"])[:, None]
            out = np.array(z["per_use"][method])
            delta[key] = dict(
                risk=panel(y - np.array(s["model"]["errors"])[:, None], y),
                use=panel((np.asarray(s["per_use"]["model"]) - out)[:, :2], den),
            )
        teach = all(
            delta[k]["risk"]["gain"][0] > 0.10 and delta[k]["risk"]["low"][0] > 0
            for k in ("P", "U")
        )
        attend = bool(
            delta["E"]["risk"]["gain"][0] > 0.05
            and delta["E"]["risk"]["low"][0] > 0
            and min(delta["E"]["use"]["gain"]) >= -0.01
            and delta["uniform"]["risk"]["low"][0] > 0
        )
        intervene = bool(
            pairs["change_count"] >= 256
            and pairs["err"] < 0.75 * pairs["needed"]
            and pairs["hold"] < 0.1 * pairs["needed"]
        )
        reuse = bool(
            min(delta["P"]["use"]["gain"]) > 0.03
            and min(delta["P"]["use"]["low"]) > 0
            and min(delta["U"]["use"]["gain"]) > 0
            and min(np.array(s["use"]["model"][:2]) - s["use"]["model"][2:]) > 0.03
        )
        direct = bool(min(delta["address"]["use"]["gain"]) >= -0.03)
        # Saving a relation in advance can improve a single-position read. An
        # identical change of coordinates after storage will always tie.
        decisions[seed] = dict(
            keep=keep,
            attend=attend,
            teach=teach,
            intervene=intervene,
            reuse=reuse,
            direct=direct,
            comparisons=delta,
            advance=bool(keep and teach and intervene and reuse and direct and attend),
        )
    return dict(
        release=release,
        panels=panels,
        decisions=decisions,
        candidate=all(panels.values())
        and all(z["advance"] for z in decisions.values()),
    )


if __name__ == "__main__":
    save(Path(sys.argv[2]), decide(Path(sys.argv[1])))
