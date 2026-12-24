import torch
from .identity import ROOT, CFG, read, verify, emit, sha


def compare(f, a, b):
    # Paired artificial parents, not two independent samples for the two questions.
    def data(key):
        return torch.tensor(f[key]["per_window"], dtype=torch.float64).mean(1)

    change = data(a) - data(b)
    g = torch.Generator().manual_seed(85486)
    draws = change[torch.randint(len(change), (4000, len(change)), generator=g)].mean(1)
    lo = float(draws.quantile(0.025))
    return dict(
        delta=float(change.mean()),
        lo=lo,
        hi=float(draws.quantile(0.975)),
        useful=bool(change.mean() >= 0.05 and lo > 0),
    )


def decide(r):
    e = r["evaluation"]
    f = e["512"]

    def guard(k):
        tests = e["challenge"][k]
        same = torch.tensor([v["group"] for v in tests]).bool().all(0).sum().item()
        return dict(
            robust=same,
            min_hard=min(v["hard"]["precise"] for v in tests),
            min_soft=min(v["soft"]["precise"] for v in tests),
            support=(
                same >= 48
                and min(v["hard"]["precise"] for v in tests) >= 48
                and e["32"][k]["both"] >= 0.70
                and f[k]["both"] >= 0.50
                and f[k]["body_hard"] < 0.75
            ),
        )

    tables = {k: guard(k) for k in f}
    comp = {
        k: compare(f, "G", k) for k in ("E", "T", "V", "C", "L", "computed", "decoded")
    }
    return dict(
        tests=tables,
        contrasts=comp,
        anchor_in_path=tables["G"]["support"] and comp["E"]["useful"],
        price_rotation=comp["T"]["useful"],
        time_rotation=comp["V"]["useful"],
        full_vs_no_rotation=comp["C"]["useful"],
        without_locations=tables["L"]["support"],
        versus_arithmetic=comp["computed"]["useful"] and comp["decoded"]["useful"],
    )


def main():
    rev = verify()
    folder = ROOT / "reports/20261224_cpu"
    records = {}
    for arm in CFG["arms"]:
        for seed in CFG["seeds"]:
            k = f"{arm}-{seed}"
            a = read(folder / (k + ".json"))
            assert (a["arm"], a["seed"], a["steps"], a["torch"], a["release"]) == (
                arm,
                seed,
                CFG["steps"],
                "2.8.0",
                rev,
            )
            assert sha(ROOT / "runs" / (k + ".pt")) == a["weights"]
            assert len(set(a["init"].values())) == 1
            records[k] = a
    assert len({v["stream"] for v in records.values()}) == 1
    assert all(
        records[f"J-{s}"]["init"] == records[f"P-{s}"]["init"] for s in CFG["seeds"]
    )
    tables = {k: decide(r) for k, r in records.items()}
    main = [tables[f"J-{s}"] for s in CFG["seeds"]]
    both = {
        k: all(m[k] for m in main) for k in main[0] if k not in ("tests", "contrasts")
    }
    both["specific_to_J"] = all(
        compare(
            {
                "J": records[f"J-{s}"]["evaluation"]["512"]["G"],
                "P": records[f"P-{s}"]["evaluation"]["512"]["G"],
            },
            "J",
            "P",
        )["useful"]
        for s in CFG["seeds"]
    )
    emit(
        "decision.json",
        dict(
            release=rev,
            results=tables,
            both=both,
            files={k: sha(folder / (k + ".json")) for k in records},
        ),
    )
    print(both)


if __name__ == "__main__":
    main()
