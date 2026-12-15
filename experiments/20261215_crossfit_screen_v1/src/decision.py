"""Apply the predeclared gates. Raw predictions stay beside the checkpoints."""

import json
import numpy as np
from .candles import C, ROOT
from .trial import sha, folder, release, write


def ci(d):
    rng = np.random.default_rng(C["bootstrap_seed"])
    draws = np.concatenate(
        [
            d[rng.integers(0, len(d), (100, len(d)))].mean(1)
            for _ in range(C["draws"] // 100)
        ]
    )
    return dict(gain=float(d.mean()), ci=np.quantile(draws, [0.025, 0.975]).tolist())


def table(rows):
    r = {}
    for j, f in enumerate(C["fields"]):
        gold = rows["target"][:, j]
        ok = gold != 0
        r[f] = {}
        for k, v in rows.items():
            if k.endswith("_" + f):
                r[f][k[: -(len(f) + 1)]] = (v[ok] * gold[ok] + 1) * 0.5
        for k in C["stores"]:
            r[f][k + "_flip"] = (
                rows[k + "_" + f][ok] != rows[k + "_prev_" + f][ok]
            ).astype(float)
    return r


def safety(a, b):
    x, y = a["price"], b["price"]
    ratio = C["price_limit"]
    diff = C["read_loss"]
    reasons = []
    for k, v in x.items():
        if k.endswith("_count"):
            passed = v > 0 and y[k] > 0
        elif k == "false":
            passed = v <= y[k] + diff
        elif k.endswith(("_precision", "_recall")):
            passed = v >= y[k] - diff
        else:
            passed = v <= y[k] * ratio
        if not passed:
            reasons.append(k)
    if a["overlap"] > b["overlap"] * ratio:
        reasons.append("overlap")
    return reasons


def compare(t, base, cur, bref, k):
    plain = ["mean8", "candle4", "close"]
    h = t["high"]
    gains = {
        ref: ci(h[k] - h[key])
        for ref, key in [
            ("init", "init_" + k),
            ("eight_facts", "facts"),
            *[(x, x) for x in plain],
        ]
    }
    gains["self"] = ci(h[k] - base["high"][k])
    checks = {
        ref: d["gain"]
        >= (
            C["transfer_gain"]
            if ref == "self"
            else 0
            if ref == "eight_facts"
            else C["initial_gain"]
        )
        and d["ci"][0] > 0
        for ref, d in gains.items()
    }
    for f in ["low", "duration"]:
        u = t[f]
        checks[f] = bool(
            u[k].mean()
            >= max(base[f][k].mean(), *(u[p].mean() for p in plain)) - C["read_loss"]
        )
    lo, hi = C["wrong_state"]
    checks["shuffled"] = all(lo <= v[k + "_wrong"].mean() <= hi for v in t.values())
    checks["slide"] = bool(
        h[k + "_flip"].mean() <= base["high"][k + "_flip"].mean() + C["read_loss"]
    )
    bad = safety(cur[k], bref[k])
    checks["prices"] = not bad
    return dict(gains=gains, fail_price=bad, checks=checks, passed=all(checks.values()))


def main():
    source = release()
    report = dict(origin=source, runs={}, decisions={})
    common = None
    for seed in C["seeds"]:
        shared = None
        summaries = {}
        tables = {}
        for kind in C["stores"]:
            for mode in C["modes"]:
                path = folder(seed, kind, mode)
                info = json.loads((path / "verified.json").read_text())
                training = info["training"]
                if (
                    source != info["origin"]
                    or sha(path / "final.pt") != info["checkpoint"]["sha256"]
                    or sha(path / "predictions.npz") != info["rows"]
                    or training["steps"] != C["steps"]
                    or (training["seed"], training["kind"], training["mode"])
                    != (seed, kind, mode)
                ):
                    raise ValueError("identity")
                with np.load(path / "predictions.npz", allow_pickle=False) as raw:
                    rows = dict(raw)
                fixed = (training["stream"], info["panel"], training["scales"])
                if common is None:
                    common = fixed
                if common != fixed:
                    raise ValueError("different streams")
                init = (
                    training["initial"],
                    training["weights"],
                    training["calibration"],
                    info["zero"],
                )
                if shared is None:
                    shared = init
                if shared != init:
                    raise ValueError("initialization/calibration")
                t = table(rows)
                summaries[kind, mode] = info["metrics"]
                tables[kind, mode] = t
                info["mean"] = {
                    f: {name: float(x.mean()) for name, x in v.items()}
                    for f, v in t.items()
                }
                info["valid"] = {f: len(v[kind]) for f, v in t.items()}
                use = rows["target"][:, 0] != 0
                info["by_length"] = {
                    str(n): float(t["high"][kind][rows["address"][use, 2] == n].mean())
                    for n in C["test_lengths"]
                }
                info["by_phase"] = {
                    str(n): float(
                        t["high"][kind][rows["address"][use, 0] % 8 == n].mean()
                    )
                    for n in range(8)
                }
                report["runs"][path.name] = info
        verdict = {}
        for k in C["stores"]:
            verdict[k] = compare(
                tables[k, "cross"],
                tables[k, "self"],
                summaries[k, "cross"],
                summaries[k, "self"],
                k,
            )
        h = tables["byte", "cross"]
        g = tables["float", "cross"]
        loss = {f: ci(h[f]["byte"] - g[f]["float"]) for f in C["fields"]}
        instant = {f: ci(g[f]["byte"] - g[f]["float"]) for f in C["fields"]}
        restored = {f: ci(h[f]["byte"] - g[f]["byte"]) for f in C["fields"]}
        bad = safety(
            summaries["byte", "cross"]["byte"], summaries["float", "cross"]["float"]
        )
        verdict["packing"] = dict(
            after_training=loss,
            instant=instant,
            byte_training_vs_posthoc=restored,
            fail_price=bad,
            passed=not bad and all(v["gain"] >= -C["read_loss"] for v in loss.values()),
        )
        report["decisions"][str(seed)] = verdict
    report["advance"] = all(
        t["byte"]["passed"] and t["packing"]["passed"]
        for t in report["decisions"].values()
    )
    write(ROOT / "runs" / "score.json", report)
    print("Synthetic gate", report["advance"])


if __name__ == "__main__":
    main()
