"""All paired checks use the same fresh synthetic parents, counted once."""

import json
import numpy as np
from .candles import C, ROOT
from .evidence import balanced, sha, save, version
from .study import stats


def paired(y, x, v):
    rng = np.random.default_rng(C["resample"])
    a = 0.5 * np.sign(y) * (np.sign(x) - np.sign(v))

    def draw(z):
        return np.concatenate(
            [
                z[rng.integers(len(z), size=(100, len(z)))].mean(1)
                for _ in range(C["bootstrap"] // 100)
            ]
        )

    g = balanced(y, x) - balanced(y, v)
    q = np.quantile((draw(a[y > 0]) + draw(a[y < 0])) * 0.5, [0.025, 0.975])
    return dict(gain=g, ci=q.tolist())


def load(name, ver):
    path = ROOT / "runs" / name
    r = json.loads((path / "verified.json").read_text())
    rec = r["receipt"]
    t = rec["report"]
    if (
        rec["sha256"] != sha(path / "final.pt")
        or r["rows"] != sha(path / "rows.npz")
        or ver != t["version"]
        or name != f"{t['seed']}-{t['arm']}"
        or t["steps"] != C["steps"]
    ):
        raise ValueError(name)
    with np.load(path / "rows.npz", allow_pickle=False) as items:
        d = dict(items)
    for k, row in r["scores"].items():
        if stats(d["truth"], d[k]) != row:
            raise ValueError("rows")
    return r, d


def main():
    ver = version()
    market = json.loads((ROOT / "runs" / "market.json").read_text())
    if market["version"] != ver:
        raise ValueError("market")
    result = dict(version=ver, market=market["periods"], runs={}, decisions={})
    v = market["periods"]["1"]["development"]
    result["market_ready"] = (
        min(v["up"], v["down"]) >= C["min_market"]
        and v["active_blocks"] >= C["min_blocks"]
    )
    unique = set()
    for seed in C["seeds"]:
        arm = {}
        for kind in C["arms"]:
            name = str(seed) + "-" + kind
            r, d = load(name, ver)
            unique.add((r["receipt"]["report"]["stream"], r["panel"]))
            result["runs"][name] = r
            arm[kind] = r, d
        r, d = arm["current"]
        first, ref = arm["first"]
        if first["receipt"]["report"]["initial"] != r["receipt"]["report"]["initial"]:
            raise ValueError("weights")
        for key in ("truth", "ratio", "exact_known", "step"):
            if not np.array_equal(d[key], ref[key]):
                raise ValueError("data")
        y = d["truth"]
        snap = r["scores"]["state_change"]
        refs = dict(
            first=ref["state_change"], untrained=d["random_change"], simple=d["ratio"]
        )
        comparisons = {k: paired(y, d["state_change"], v) for k, v in refs.items()}
        record = r["record"]
        wrong = r["scores"]["wrong"]["direction"]
        checks = dict(
            sample=min(r["support"]["up"], r["support"]["down"]) >= C["min_each"],
            direction=snap["direction"] >= C["min_direction"],
            incremental=all(
                x["gain"] >= C["min_gain"] and x["ci"][0] > 0
                for x in comparisons.values()
            ),
            stability=snap["same_one"] >= C["min_stable"]
            and snap["skill"] >= C["fit_rate"],
            wrong=C["wrong"][0] <= wrong <= C["wrong"][1],
            price=record["mae"] <= C["max_price"]
            and record["overlap"] <= C["max_price"]
            and record["last"] <= C["max_boundary"]
            and record["gap"] <= C["pass_gap"],
            turns=min(record["precision"], record["recall"]) >= C["pass_recall"],
            constant=r["flat_change"] == 0.0 and r["common_exact"],
        )
        result["decisions"][seed] = dict(
            checks=checks,
            paired=comparisons,
            screen=all(checks.values()),
            stronger_than_exact_aggregates=snap["direction"]
            > r["scores"]["exact_known"]["direction"],
        )
    if len(unique) != 1:
        raise ValueError("exposure")
    result["supports_mechanism_trial"] = result["market_ready"] and all(
        d["screen"] for d in result["decisions"].values()
    )
    save(ROOT / "runs" / "score.json", result)
    print("Screen", result["supports_mechanism_trial"])


if __name__ == "__main__":
    main()
