from .identity import verify, ROOT, CFG, sha, read, emit


def safety(r, b):
    def floor(a):
        x = a["512"]
        p = x["price"]
        return (
            min(
                p["four"],
                p["early"],
                p["recent"],
                p["one"],
                p["wide"],
                1 - p["fake"],
                x["tail"]["isolated"],
                x["past"]["isolated"],
                a["compressed_tail"]["four"],
                *(v["price"]["four"] for v in a["scales"].values()),
            )
            >= 0.5
            and p["turn_recall"] >= 0.90
            and p["turn_false"] <= 0.30
        )

    x = r["512"]["price"]
    y = b["512"]["price"]
    return (
        floor(r)
        and all(
            x[k] >= y[k] - 0.02
            for k in ("four", "early", "recent", "one", "wide", "turn_recall")
        )
        and all(x[k] <= y[k] + 0.02 for k in ("fake", "turn_false"))
        and all(
            r["512"][k]["isolated"] >= b["512"][k]["isolated"] - 0.02
            for k in ["past", "tail"]
        )
        and r["compressed_tail"]["four"] >= b["compressed_tail"]["four"] - 0.02
    )


def judge(rows):
    m, j = rows["M"], rows["J"]

    def good(a, n):
        f = a["paired"]["problem"][n]
        return (
            min(f[t]["direct"]["all_four"] for t in ("high", "low")) >= 48
            and max(
                *[f[t]["direct"]["error"] for t in ("high", "low")],
                *f["ordinary"][0],
                *f["ordinary"][1],
            )
            < 0.75
        )

    def gain(a, b, n):
        x, y = [r["paired"]["problem"][n] for r in (a, b)]
        return (
            x["both"] >= y["both"] + 10
            and max(*x["ordinary"][0], *x["ordinary"][1])
            <= max(*y["ordinary"][0], *y["ordinary"][1]) - 0.10
        )

    def roll(a):
        return all(
            row["interior"]["both"] >= 0.98 and row["first"]["both"] >= 0.90
            for panel in a["paired"]["roll"]
            for row in panel.values()
        )

    def transfer(a):
        return all(
            x <= y
            for x, y in zip(
                a["metrics"]["walk"]["affine"], a["metrics"]["walk"]["current_close"]
            )
        )

    def order(a):
        return a["metrics"]["order"]["direct_complete"] >= max(
            48,
            rows["P"]["metrics"]["order"]["direct_complete"] + 10,
            j["metrics"]["order"]["direct_complete"] + 10,
        )

    def paired_gap(a):
        f = a["paired"]["problem"]["512"]
        return f["low_only"] - f["high_only"] >= 24

    def paths(a):
        b = a["paired"]["paths"]
        return all(v["both_interior"] >= 0.98 for v in b.values())

    status = dict(
        original_skew=paired_gap(j),
        J_roll=roll(j),
        P_roll=roll(rows["P"]),
        J_price_order=paths(j),
        P_price_order=paths(rows["P"]),
        M_short=good(m, "16"),
        M_long=good(m, "512"),
        M_improves_both_controls=all(gain(m, rows[k], "512") for k in ("J", "D")),
        M_price=safety(m["metrics"], j["metrics"]),
        M_roll=roll(m),
        M_price_order=paths(m),
        M_walk=transfer(m),
        M_order=order(m),
    )
    status["keep_mirror"] = all(v for k, v in status.items() if k.startswith("M_"))
    return status


def main():
    rev = verify()
    folder = ROOT / "reports/20261224_cpu"
    result = {"release": rev, "seeds": {}, "files": {}}
    parents = read(ROOT / "configs/parents.json")
    for seed in CFG["seeds"]:
        rows = {}
        for arm in CFG["arms"]:
            key = f"{arm}-{seed}"
            path = folder / (key + ".json")
            r = read(path)
            assert (r["release"], r["seed"], r["arm"], r["torch"], r["steps"]) == (
                rev,
                seed,
                arm,
                "2.8.0",
                CFG["steps"],
            )
            assert all(
                (g["query"] > 0) == (arm != "P") for g in r["gradients"].values()
            )
            assert r["weights_sha"] == sha(ROOT / "runs" / (key + ".pt"))
            assert r["original"] == parents[f"J-{seed}"]["data"]
            if key in parents:
                assert all(r[k] == v for k, v in parents[key].items())
            rows[arm] = r
            result["files"][path.name] = sha(path)
        for key in ("init", "params", "original", "quotes", "paired_base"):
            assert len({r[key] for r in rows.values()}) == 1
        assert len({r["data"] for r in rows.values()}) == 3
        for n in ("16", "512"):
            for s in ("high", "low"):
                assert (
                    abs(rows["P"]["paired"]["problem"][n][s]["direct"]["signed_gain"])
                    < 1e-4
                )
        result["seeds"][str(seed)] = judge(rows)
    result["both"] = {
        k: all(a[k] for a in result["seeds"].values())
        for k in result["seeds"][str(seed)]
    }
    emit("decision.json", result)
    print(result["both"])


if __name__ == "__main__":
    main()
