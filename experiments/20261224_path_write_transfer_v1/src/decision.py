"""Single paired comparison, no seed pooling."""

import numpy as np

from .identity import CFG, ROOT, emit, read, sha, verify


def table(r):
    m = r["walk"]["methods"]
    a = r["crossed"]["methods"]
    p = r["price"]["metrics"]

    def protected(k):
        v = p[k]
        return (
            r["price"]["drift"] <= 0.002
            and min(v[t] for t in ["four", "early", "recent", "one"]) >= 0.98
            and v["first"] >= 0.90
            and v["turn_recall"] >= 0.90
            and v["turn_false"] <= 0.30
            and all(
                v[t] >= p["L"][t] - 0.02
                for t in ["four", "early", "recent", "one", "first", "turn_recall"]
            )
            and v["turn_false"] <= p["L"]["turn_false"] + 0.02
        )

    def contrast(k, q):
        x = np.array(a[k]["by_group"]) - np.array(a[q]["by_group"])
        ii = np.random.default_rng(64321).integers(len(x), size=(4000, len(x)))
        ci = np.quantile(x[ii].mean(1), [0.025, 0.975])
        return dict(
            gain=int(x.sum()), ci=ci.tolist(), clear=bool(x.sum() >= 10 and ci[0] > 0)
        )

    def use(k):
        return (
            protected(k)
            and a[k]["precise"] >= 48
            and m[k]["order"] >= 0.85
            and m[k]["body_rel"] < 0.65
            and all(contrast(k, j)["clear"] for j in ("L", "U", "E", "I"))
        )

    return dict(
        protection=protected("R"),
        R=use("R"),
        A=use("A"),
        R_comparisons={
            j: contrast("R", j) for j in ("L", "E", "U", "I", "A", "H", "arithmetic")
        },
        A_comparisons={
            j: contrast("A", j) for j in ("L", "E", "U", "I", "H", "arithmetic")
        },
        walk={k: [v["order"], v["body_rel"]] for k, v in m.items()},
        cross={k: [v["sign"], v["precise"]] for k, v in a.items()},
    )


def main():
    rev = verify()
    d = ROOT / "reports" / "20261224_cpu"
    rows = {}
    for arm in CFG["arms"]:
        for seed in CFG["seeds"]:
            k = f"{arm}-{seed}"
            r = read(d / (k + ".json"))
            assert r["release"] == rev and r["sha"] == sha(ROOT / "runs" / (k + ".pt"))
            assert read(d / (k + "-recheck.json")) == dict(
                sha=r["sha"], replayed=True, release=rev
            )
            assert (
                r["walk"]["n"] == CFG["examples"]
                and r["crossed"]["n"] == 4 * CFG["controls"]
            )
            rows[k] = r
    assert len({r["train"]["stream"] for r in rows.values()}) == 1
    assert all(
        rows["J-" + str(s)]["init"] == rows["P-" + str(s)]["init"] for s in CFG["seeds"]
    )
    tests = {k: table(v) for k, v in rows.items()}
    questions = {}
    for arm in CFG["arms"]:
        pair = [tests[arm + "-" + str(s)] for s in CFG["seeds"]]
        questions[arm] = {
            key: all(m[key] for m in pair) for key in ["protection", "R", "A"]
        }
        questions[arm]["extra_pair_geometry"] = all(
            m["R"]
            and m["R_comparisons"]["A"]["clear"]
            and m["walk"]["R"][1] <= m["walk"]["A"][1]
            for m in pair
        )
    emit(
        "decision.json",
        dict(
            release=rev,
            comparisons=tests,
            checks=questions,
            support=read(d / "support.json")["total"],
            files={k: sha(d / (k + ".json")) for k in rows},
        ),
    )
    print(questions)
    for k, m in tests.items():
        print(k, m["cross"], m["walk"])


if __name__ == "__main__":
    main()
