from .identity import CFG, verify, read, emit, ROOT, sha


def summary(rows):
    f, s, j, k, p = [rows[a]["metrics"] for a in "FSJKP"]

    def worst(r):
        return min(a["price"]["four"] for a in r["scales"].values())

    def stable(r):
        return all(
            v["max_content"] <= 1e-5 and v["max_price"] <= 1e-4
            for v in r["scales"].values()
        )

    def passed(r):
        b = r["512"]
        m = b["price"]
        return (
            min(
                m["four"],
                m["early"],
                m["recent"],
                m["one"],
                m["wide"],
                1 - m["fake"],
                b["tail"]["isolated"],
                b["past"]["isolated"],
                r["compressed_tail"]["four"],
                worst(r),
            )
            >= 0.5
            and m["turn_recall"] >= 0.90
            and m["turn_false"] <= 0.30
        )

    def safety(j, s):
        x, y = j["512"]["price"], s["512"]["price"]
        return (
            all(
                x[v] >= y[v] - 0.02
                for v in ("four", "early", "recent", "turn_recall", "one", "wide")
            )
            and all(x[v] <= y[v] + 0.02 for v in ("fake", "turn_false"))
            and all(
                j["512"][v]["isolated"] >= s["512"][v]["isolated"] - 0.02
                for v in ("tail", "past")
            )
            and j["compressed_tail"]["four"] >= s["compressed_tail"]["four"] - 0.02
        )

    def retrieval(n):
        r = j["follow"][n]
        for i, side in enumerate(("high", "low")):
            q = r[side]["affine"]
            if not (
                q["all_four"] >= 48 and q["error"] < 0.75 and r["affine"][i] < 0.75
            ):
                return False
            for ref in (p, s):
                ctrl = ref["follow"][n]
                if (
                    q["all_four"] < ctrl[side]["affine"]["all_four"] + 10
                    or r["affine"][i] > ctrl["affine"][i] - 0.1
                ):
                    return False
        return True

    def transfer():
        return j["order"]["direct_complete"] >= max(
            48, s["order"]["direct_complete"] + 10, p["order"]["direct_complete"] + 10
        )

    return dict(
        scale_law=stable(s) and stable(j),
        scale_gain=worst(s) >= worst(f) + 0.1,
        price_S=passed(s),
        price_J=passed(j),
        joint_protected=safety(j, s),
        short_lookup=retrieval("16"),
        long_lookup=retrieval("512"),
        walk_guard=all(
            a <= b for a, b in zip(j["walk"]["affine"], j["walk"]["current_close"])
        ),
        new_order=transfer(),
    )


def main():
    rev = verify()
    out = dict(release=rev, files={}, by_seed={})
    for seed in CFG["seeds"]:
        rows = {}
        for arm in CFG["arms"]:
            path = ROOT / "reports/20261224_cpu" / f"{arm}-{seed}.json"
            r = read(path)
            assert (
                r["release"] == rev
                and r["steps"] == CFG["steps"]
                and r["seed"] == seed
                and r["arm"] == arm
                and r["torch"] == "2.8.0"
            )
            assert all(
                (g["query"] > 0) == (arm in "JK") for g in r["gradients"].values()
            )
            if arm == "P":
                for row in r["metrics"]["follow"].values():
                    for side in ("high", "low"):
                        assert abs(row[side]["affine"]["signed_interaction"]) < 1.0e-4
            out["files"][path.name] = sha(path)
            rows[arm] = r
        for key in ("init", "data", "params"):
            assert len({r[key] for r in rows.values()}) == 1
        out["by_seed"][str(seed)] = summary(rows)
    out["both"] = {
        k: all(row[k] for row in out["by_seed"].values())
        for k in out["by_seed"][str(seed)]
    }
    emit("decision.json", out)
    print(out["both"])


if __name__ == "__main__":
    main()
