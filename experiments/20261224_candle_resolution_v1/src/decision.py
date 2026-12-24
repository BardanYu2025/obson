from .identity import CFG, ROOT, emit, read, verify, sha


def judge(rows):
    a = rows["A"]["metrics"]["512"]
    d = rows["D"]["metrics"]["512"]
    p = a["price"]
    q = d["price"]
    return {
        "price": all(q[k] >= p[k] + 0.20 for k in ("four", "early", "recent"))
        and q["four"] >= 0.50,
        "local": all(
            d[k]["isolated"] >= max(0.50, a[k]["isolated"] + 0.20)
            for k in ("tail", "past")
        ),
        "contact": q["fake"] <= p["fake"]
        and q["one"] >= p["one"]
        and q["wide"] >= p["wide"],
        "safety": q["turn_recall"] >= p["turn_recall"] - 0.02
        and q["turn_false"] <= p["turn_false"] + 0.02
        and q["p95_ticks"] <= p["p95_ticks"],
        "edge_over_C": q["fake"] < rows["C"]["metrics"]["512"]["price"]["fake"]
        and all(
            q[k] >= rows["C"]["metrics"]["512"]["price"][k] - 0.02
            for k in ("one", "wide", "four")
        ),
        "structure": rows["D"]["final_order"]["direct_complete"]
        >= max(
            48,
            rows["D"]["initial_order"]["direct_complete"] + 10,
            rows["P"]["final_order"]["direct_complete"] + 10,
        ),
    }


def main():
    rev = verify()
    out = {"release_commit": rev, "files": {}, "checks": {}}
    for seed in CFG["seeds"]:
        rows = {}
        for arm in CFG["arms"]:
            path = ROOT / "reports" / "20261224_cpu" / f"{arm}-{seed}.json"
            r = read(path)
            assert r["arm"] == arm and r["seed"] == seed and r["release_commit"] == rev
            assert r["steps"] == CFG["steps"] and r["torch"] == "2.8.0"
            rows[arm] = r
            out["files"][path.name] = sha(path)
        for key in ("shared_init", "data"):
            assert len({r[key] for r in rows.values()}) == 1
        for group in ("AB", "CDP"):
            assert len({rows[k]["init"] for k in group}) == 1
        assert rows["P"]["final_order"]["interaction"] == 0
        out["checks"][str(seed)] = judge(rows)
    out["both"] = {
        k: all(v[k] for v in out["checks"].values()) for k in out["checks"][str(seed)]
    }
    emit("decision.json", out)


if __name__ == "__main__":
    main()
