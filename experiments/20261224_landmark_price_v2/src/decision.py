import numpy as np

from .identity import CFG, ROOT, emit, read, sha, verify


def compare(out, x, y):
    gap = np.subtract(out[x]["risk"], out[y]["risk"]) * -1
    sel = np.random.default_rng(240011).integers(len(gap), size=(4000, len(gap)))
    ci = np.quantile(gap[sel].mean(1), [0.025, 0.975])
    return dict(
        net=float(gap.mean()),
        ci=ci.tolist(),
        clear=bool(gap.mean() >= 0.05 and ci[0] > 0),
    )


def score(r):
    control = ["B", "I", "M", "F"]
    grid = r["grid"]
    b, a = grid["price_before"], grid["price_after"]
    fields = ["four", "one", "first", "recent", "early", "turn_recall"]
    intact = (
        grid["drift"] <= 0.002
        and min(a[k] for k in fields[:2] + fields[3:5]) >= 0.98
        and a["first"] >= 0.9
        and a["turn_recall"] >= 0.9
        and a["turn_false"] <= 0.30
        and max(b[k] - a[k] for k in fields) <= 0.02
        and a["turn_false"] <= b["turn_false"] + 0.02
    )
    w = r["walk"]["results"]
    pairs = {k: compare(w, "T", k) for k in control + ["G"]}
    stress = {k: v["both"] for k, v in r["turns"]["results"].items()}
    gate = stress["T"] >= 48 and all(stress["T"] - stress[k] >= 10 for k in control)
    net = all(pairs[k]["clear"] for k in control) and w["T"]["mean_risk"] < 0.9
    close = w["T"]["mean_risk"] <= w["G"]["mean_risk"] + 0.05
    norm = [s["gradient_max_defect"] for s in r["train"]["gradient"]]
    checks = dict(
        prices=intact,
        isolated=all(
            x["full_max_error"] < 0.5 and x["full_change_defect"] < 0.5
            for x in r["spike"]
        ),
        gradient=max(norm) < 2e-7 and r["train"]["history"][0]["T_B"][0][-1] > 1e-6,
        bend=gate,
        ordinary=net,
        close_to_arithmetic=close,
    )
    return dict(
        checks=checks,
        passed=all(checks.values()),
        contrast=pairs,
        stress=stress,
        risk={
            name: {k: v["mean_risk"] for k, v in r[name]["results"].items()}
            for name in ["walk", "shake", "grid", "turns"]
        },
    )


def main():
    rev = verify()
    d = ROOT / "reports" / "20261224_cpu"
    records = {}
    for arm in CFG["arms"]:
        for seed in CFG["seeds"]:
            k = f"{arm}-{seed}"
            a = read(d / (k + ".json"))
            assert a["release"] == rev and a["sha"] == sha(ROOT / "runs" / (k + ".pt"))
            assert read(d / (k + "-recheck.json")) == dict(
                sha=a["sha"], replayed=True, release=rev
            )
            assert (
                a["walk"]["n"] == CFG["examples"]
                and a["turns"]["n"] == 4 * CFG["controls"]
            )
            records[k] = a
    assert len({r["train"]["stream"] for r in records.values()}) == 1
    assert all(
        records[f"J-{s}"]["train"]["init"] == records[f"P-{s}"]["train"]["init"]
        for s in CFG["seeds"]
    )
    table = {k: score(v) for k, v in records.items()}
    checks = {
        arm: all(table[f"{arm}-{seed}"]["passed"] for seed in CFG["seeds"])
        for arm in CFG["arms"]
    }
    emit(
        "decision.json",
        dict(
            release=rev,
            checks=checks,
            table=table,
            market=read(d / "market.json")["total"],
            files={k: sha(d / (k + ".json")) for k in records},
        ),
    )
    print(checks)
    for k, r in table.items():
        print(k, r["checks"], r["stress"], r["risk"]["walk"])


if __name__ == "__main__":
    main()
