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


def stability(sc):
    a, b = sc["equal"], sc["edited"]
    l, r = [np.array(obj["new_sign"]) for obj in [a, b]]
    out = {}
    for k, mask in [("flip", l * r < 0), ("hold", l * r > 0)]:
        v = {"n": int(mask.sum())}
        for method in a["new"]:
            first = np.asarray(a["new"][method])[mask]
            second = np.asarray(b["new"][method])[mask]
            v[method] = float(np.mean(first * second)) if len(first) else 0.0
        out[k] = v
    return out


def decide(d):
    release = sha(ROOT / "release.json")
    for f, v in read(ROOT / "release.json")["files"].items():
        ensure(sha(ROOT / f) == v, "source")
    m = read(d / "market.json")
    ensure(m["release"] == release and set(m["panels"]) == {"later", "other"}, "market")
    markets = {}
    for name, data in m["panels"].items():
        ensure(set(data) == {"all", "repeat"}, "scopes")
        for scope, row in data.items():
            sc = row["scores"]
            y = summarize(sc, list(sc), "C", row["block"])
            enough = y["effective"] >= 12 and y["n"] >= (150 if scope == "all" else 50)
            y["support"] = bool(enough)
            # Is a nontrivial order signal available in the training tape?
            y["pass"] = bool(
                enough
                and y["rate"]["C"] > 0.55
                and y["low"]["prices"] > 0
                and (
                    scope == "repeat"
                    or (y["low"]["M"] > 0 and y["rate"]["C"] - y["rate"]["M"] >= 0.025)
                )
            )
            markets[name + "_" + scope] = y
    results = {}
    for seed in (873, 874):
        records = {k: read(d / f"{seed}-{k}.json") for k in "PMJC"}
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
            for s, t in v["scores"].items():
                base = records["P"]["scores"][s]
                ensure(
                    t["inputs"] == base["inputs"] and t["new_sign"] == base["new_sign"],
                    "test identity",
                )
                for width in ("same", "new"):
                    ensure(len(t[width]["record"]) == 4096, "count")
                    for name, vals in t[width].items():
                        if name not in ("record", "linear"):
                            ensure(vals == base[width][name], "same benchmarks")
        checks = {}
        checks["precision"] = all(
            max(v["maxima"][:2]) <= 0.001
            and v["orth"] <= 0.0001
            and v["frame"] <= 0.0001
            for a in records.values()
            for v in [*a["curve"].values(), *a["scores"].values()]
        )
        checks["prediction"] = all(
            t["averages"][0] < 0.5 * t["averages"][1]
            for t in (
                records["C"]["scores"]["ordinary"],
                records["C"]["scores"]["equal"],
            )
        )
        scores = {}
        for group in ["ordinary", "equal"]:
            for width in ["same", "new"]:
                table = {
                    k + "_" + how: v["scores"][group][width][how]
                    for k, v in records.items()
                    for how in ("record", "linear")
                }
                table.update(
                    {
                        k: v
                        for k, v in records["P"]["scores"][group][width].items()
                        if k not in ("record", "linear", "parent", "oracleC")
                    }
                )
                y = summarize(table, list(table), "C_record")
                scores[group + "_" + width] = y
                if width == "new":
                    rate = y["rate"]["C_record"]
                    checks[group] = bool(
                        y["n"] >= 2000
                        and rate > 0.56
                        and rate >= y["rate"]["J_record"] - 0.02
                        and rate >= y["rate"]["C"] - 0.06
                        and all(
                            y["low"][k] > 0 and rate - y["rate"][k] >= 0.03
                            for k in ["P_record", "M_record", "prices", "increments"]
                        )
                    )
        swaps = {arm: stability(v["scores"]) for arm, v in records.items()}
        checks["switch"] = bool(
            all(
                swaps["C"][k]["n"] >= 150
                and swaps["C"][k]["record"] > swaps["P"][k]["record"]
                for k in ["flip", "hold"]
            )
        )
        results[seed] = dict(
            checks=checks, scores=scores, swaps=swaps, passed=all(checks.values())
        )
    return dict(
        release=release,
        market=markets,
        synthetic=results,
        candidate=all(v["pass"] for v in markets.values())
        and all(v["passed"] for v in results.values()),
    )


if __name__ == "__main__":
    save(Path(sys.argv[2]), decide(Path(sys.argv[1])))
