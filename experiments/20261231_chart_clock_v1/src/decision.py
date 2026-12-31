"""One fixed decision. New schedules, price worlds and real training data are separate."""

from pathlib import Path
import sys
import numpy as np
from base import ROOT, sha, read, save, ensure


def summarize(scores, keys, primary, block=None):
    x = np.asarray([scores[k] for k in keys], dtype=float).T
    ensure(
        np.all(np.isin(x, [-1, 0, 0.5, 1])) and np.all((x < 0) == (x[:, :1] < 0)),
        "same denominator",
    )
    valid = x[:, 0] >= 0
    if block is None:
        block = np.arange(len(x)) // 32
    kept = np.array(block)[valid]
    labels, ix = np.unique(kept, return_inverse=True)
    ensure(len(labels) > 1, "blocks")
    x = x[valid]
    sums = np.zeros((len(labels), len(keys)))
    np.add.at(sums, ix, x)
    counts = np.bincount(ix).astype(float)
    w = np.random.default_rng(53373).multinomial(
        len(labels), np.full(len(labels), 1 / len(labels)), 4000
    )
    boot = (w @ sums) / (w @ counts)[:, None]
    mu = x.mean(0)
    z = keys.index(primary)
    lo, hi = np.quantile(boot[:, z, None] - boot, [0.025, 0.975], axis=0)
    return dict(
        all=len(valid),
        n=len(x),
        blocks=len(labels),
        effective=float(len(x) ** 2 / (counts @ counts)),
        rate=dict(zip(keys, mu.tolist())),
        low=dict(zip(keys, lo.tolist())),
        high=dict(zip(keys, hi.tolist())),
    )


def conflicts(s, maps):
    a, b = [np.asarray(s[k + "_sign"]) for k in ("local", "time")]
    out = {}
    for label, mask in [("same", a * b > 0), ("opp", a * b < 0)]:
        out[label] = {"n": int(mask.sum())}
        for key, (l, r) in maps.items():
            # Both assignments have to be right. A tied prediction cannot win.
            v = (np.asarray(l) == 1) & (np.asarray(r) == 1)
            out[label][key] = float(v[mask].mean()) if mask.any() else 0.0
    return out


def pair(s, l, t):
    return s["local"][l], s["time"][t]


def test_market(m):
    out = {}
    for p, scopes in m["panels"].items():
        ensure(set(scopes) == {"all", "repeat"}, "scopes")
        for scope, row in scopes.items():
            s = row["scores"]
            r = {}
            for task, own, other in [
                ("local", "C", "G"),
                ("time", "G", "C"),
                ("new", "C", "G"),
            ]:
                y = summarize(s[task], list(s[task]), own, row["block"])
                enough = y["effective"] >= 12 and y["n"] >= (
                    150 if scope == "all" else 50
                )
                a = y["rate"][own]
                gap = a - y["rate"][other]
                ok = (
                    (
                        gap >= 0.05
                        and y["low"][other] > 0
                        and a > (0.60 if own == "G" else 0.54)
                    )
                    if scope == "all"
                    else (gap > 0 and a > 0.50)
                )
                y["gate"] = bool(enough and ok)
                r[task] = y
            r["conflict"] = conflicts(
                s, {"target": pair(s, "C", "G"), "simple": pair(s, "cov", "centered")}
            )
            r["pass"] = r["time"]["gate"] and r["local"]["gate"]
            out[p + "_" + scope] = r
    return out


def panel(data):
    d = data["D"]
    r = {}
    for task, own, other, specialist, teacher in [
        ("local", "local", "time", "L", "C"),
        ("time", "time", "local", "T", "G"),
        ("new", "local", "time", "L", "C"),
    ]:
        comp = {
            **d[task],
            "special": data[specialist][task][own],
            "reader": data["P"][task][own],
        }
        y = summarize(comp, list(comp), own)
        rate = y["rate"]
        a = rate[own]
        y["gate"] = bool(
            y["n"] >= 3000
            and a > (0.55 if own == "local" else 0.65)
            and a - rate[other] >= 0.05
            and y["low"][other] > 0
            and a - rate["special"] >= -0.03
            and a - rate[teacher] >= -0.05
            and (
                a - rate["reader"] >= 0.05 and y["low"]["reader"] > 0
                if own == "local"
                else a - rate["reader"] >= -0.03
            )
        )
        r[task] = y
    maps = {k: pair(s, "local", "time") for k, s in data.items()}
    maps.update(
        teacher=pair(d, "C", "G"),
        simple=pair(d, "cov", "centered"),
        one=pair(d, "record", "record"),
    )
    conf = conflicts(d, maps)
    y = conf["opp"]
    r["conflict"] = conf
    r["pass"] = bool(
        r["local"]["gate"]
        and r["time"]["gate"]
        and y["n"] >= 500
        and y["D"] > 0.30
        and y["D"] - y["P"] >= 0.05
    )
    return r


def decide(d):
    release = sha(ROOT / "release.json")
    for f, v in read(ROOT / "release.json")["files"].items():
        ensure(sha(ROOT / f) == v, "source")
    m = read(d / "market.json")
    ensure(m["release"] == release and set(m["panels"]) == {"later", "other"}, "market")
    markets = test_market(m)
    trials = {}
    for seed in (873, 874):
        records = {k: read(d / f"{seed}-{k}.json") for k in "PLTD"}
        safe = True
        for arm, v in records.items():
            ensure(
                v["release"] == release
                and v["arm"] == arm
                and v["seed"] == seed
                and v["parent"]
                == read(ROOT / "configs/parents.json")[str(seed)]["checkpoint"],
                "label",
            )
            ensure(
                list(v["curve"]) == ["0", "128", "512", "1024", "1536", "2048"],
                "budget",
            )
            for k in ["init", "identity", "parameters"]:
                ensure(v[k] == records["P"][k], k)
            ensure(set(v["scores"]) == {"ordinary", "equal", "edited"}, "test")
            for t, a in v["scores"].items():
                p = records["P"]["scores"][t]
                for k in ["inputs", "new_sign", "time_sign", "local_sign"]:
                    ensure(a[k] == p[k], k)
                for k in ["new", "local", "time"]:
                    for f in ["parent", "C", "G", "prices", "centered", "cov"]:
                        ensure(a[k][f] == p[k][f], f)
            for a in [*v["scores"].values(), *v["curve"].values()]:
                safe = (
                    safe
                    and max(a["maxima"][:2]) < 0.001
                    and max(a["frame"], a["orth"]) < 1e-4
                )
        curve = records["D"]["curve"]
        fit = all(
            y < x / 2
            for x, y in zip(curve["0"]["averages"][:2], curve["2048"]["averages"][:2])
        )
        r = {
            s: panel({k: v["scores"][s] for k, v in records.items()})
            for s in ("ordinary", "equal", "edited")
        }
        trials[str(seed)] = dict(
            panels=r,
            safe=safe,
            fit=fit,
            passed=bool(safe and fit and r["ordinary"]["pass"] and r["equal"]["pass"]),
        )
    candidate = all(u["passed"] for u in trials.values()) and all(
        v["pass"] for v in markets.values()
    )
    return dict(release=release, trials=trials, markets=markets, candidate=candidate)


if __name__ == "__main__":
    save(Path(sys.argv[2]), decide(Path(sys.argv[1])))
