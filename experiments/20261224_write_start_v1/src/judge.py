"""Paired last-step criteria. A yes requests an engineering comparison only."""

import json, sys
from pathlib import Path
import numpy as np
from .seal import check, save


def read(path):
    return json.loads(path.read_text())


def judge(root, commit):
    market = read(root / "market.json")
    assert market == read(root / "market-repeat.json") and market["revision"] == commit
    support = market["periods"]["1"]["support"]
    res = {}
    for seed in (1101, 1102):
        r, a, u, v = [
            read(root / f"{n}-{seed}-{arm}" / "result.json")
            for n in (64, 512)
            for arm in ("random", "aligned")
        ]
        for n, (x, y) in ((64, (r, a)), (512, (u, v))):
            for k in (
                "rest",
                "fit",
                "init",
                "parameters",
                "revision",
                "steps",
                "top_energy",
            ) + (("train", "raw") if n == 64 else ()):
                assert x[k] == y[k], k
            for t, arm in ((x, "random"), (y, "aligned")):
                assert (
                    t["revision"] == commit
                    and t["dim"] == n
                    and t["seed"] == seed
                    and t["arm"] == arm
                )
                assert t["steps"] == (2048 if n == 64 else 0)
                if n == 64:
                    assert (
                        f"Clean replay passed {seed} {arm}"
                        in (root / f"64-{seed}-{arm}.log").read_text()
                    )
            assert x["init"] == x["start"] and x["start"] != y["start"]
        assert r["raw"]["all_four"] == 0

        def abs_price(z):
            d = z["result"]
            p = d["prices"]
            return (
                p["quote"] >= 0.95
                and min(d["wick"]) >= 0.95
                and p["recall"] >= 0.90
                and p["false"] <= 0.05
                and d["order"]["all_locations"] >= 0.9 * 384
            )

        def transfer(z):
            q = z["result"]["order"]
            baseline = max(r["raw"]["all_four"], z["before_order"]["all_four"])
            return (
                q["direct"] >= 0.70
                and q["all_four"] >= 0.20 * 384
                and q["all_four"] >= baseline + 0.05 * 384
            )

        left, right = r["result"]["prices"], a["result"]["prices"]
        early_gain = 1 - sum(
            y["monitor"]["mae"] for y in a["curve"] if y["step"] in (128, 256, 512)
        ) / sum(y["monitor"]["mae"] for y in r["curve"] if y["step"] in (128, 256, 512))
        l, h = [np.array(t["per"]) for t in (left, right)]
        take = np.random.default_rng(88240).integers(len(l), size=(2000, len(l)))
        ci = np.quantile(1 - h[take].mean(1) / l[take].mean(1), [0.025, 0.975]).tolist()
        nested = dict(
            tail_protected=all(right[k] <= 1.05 * left[k] for k in ("early", "late")),
            detail_protected=min(np.array(a["result"]["wick"]) - r["result"]["wick"])
            >= -0.02
            and right["quote"] >= left["quote"] - 0.02
            and right["recall"] >= left["recall"] - 0.02
            and right["false"] <= left["false"] + 0.01,
            stable=right["mae"] <= left["mae"] * 1.05,
            full_pressure=min(v["retention"][k] for k in ("early", "late")) >= 0.5
            and v["retention"]["p10"] >= 0.25
            and v["retention"]["mean"] >= 2 * u["retention"]["mean"],
            faster=early_gain >= 0.10,
            aligned_accuracy=abs_price(a),
        )
        res[str(seed)] = dict(
            criteria={k: bool(x) for k, x in nested.items()},
            early_gain=early_gain,
            final_mae_reduction=1 - h.mean() / l.mean(),
            interval=ci,
            random_accuracy=abs_price(r),
            aligned_transfer=transfer(a),
            random_transfer=transfer(r),
            local_candidate=all(nested.values()),
        )
    return dict(
        seeds=res,
        market_support=support,
        mechanism_gpu=bool(support and all(z["local_candidate"] for z in res.values())),
        semantic_signal=all(z["aligned_transfer"] for z in res.values()),
        launch=False,
    )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    ans = judge(root, check())
    print(ans)
    save(root / "decision.json", ans)
