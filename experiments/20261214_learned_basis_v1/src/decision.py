"""Primary contrasts specified in DECISION.md. No selection across seeds or recipes."""

import numpy as np
from .judge import ci
from .offsets import same_content


def contrast(new, base, cfg):
    g = cfg["gates"]
    keys = cfg["questions"]
    f, b = new["fresh"], base["fresh"]
    improvement = ci(f["order"]["per_pair_accuracy"], b["order"]["per_pair_accuracy"])
    tests = dict(
        order=improvement["gain"] >= g["order_gain"] and improvement["pair95"][0] > 0,
        old_checks=same_content(new["metrics"], cfg)["passed"],
    )
    for k in keys:
        if k != "order":
            tests[k] = f[k]["mean_accuracy"] >= b[k]["mean_accuracy"] - g["other_cost"]
        a0 = new["offsets"][k]["mean_accuracy"]
        tests["keep_" + k] = a0 >= max(
            g["query"], base["offsets"][k]["mean_accuracy"] - g["retention"]
        )
    for field in ("fresh", "offsets"):
        changes = [
            new[field][k]["mean_flip"] - base[field][k]["mean_flip"] for k in keys
        ]
        tests[field + "_stable"] = (
            max(new[field][k]["mean_flip"] for k in keys) <= g["stability"]
            and sum(changes) / len(keys) <= g["flip_cost"]
        )
    x, y = f["detail"], b["detail"]
    gain = 1 - x["delta_mae"] / y["delta_mae"]
    tests.update(
        delta=gain >= g["detail_gain"],
        turn=x["f1"] >= y["f1"] - g["other_cost"],
        close=x["close_mae"] <= y["close_mae"] * (1 + g["other_cost"]),
    )
    return dict(
        order=improvement,
        relative_delta_reduction=gain,
        checks=tests,
        passed=all(tests.values()),
    )


def decision(results, cfg):
    out = {}
    for recipe in ["replay", "balanced"]:
        control = "static_" + recipe
        for variant in ["both", "channel", "band"]:
            candidate = variant + "_" + recipe
            pairs = {
                s: contrast(batch[candidate], batch[control], cfg)
                for s, batch in results.items()
            }

            def pooled(k):
                return np.mean(
                    [
                        v[k]["fresh"]["order"]["per_pair_accuracy"]
                        for v in results.values()
                    ],
                    axis=0,
                )

            out[candidate] = dict(
                primary=variant == "both",
                by_seed=pairs,
                pooled_order=ci(pooled(candidate), pooled(control)),
                passed=len(pairs) == len(cfg["seeds"])
                and all(v["passed"] for v in pairs.values()),
            )
    return dict(
        comparisons=out,
        both_recipes=all(v["passed"] for v in out.values() if v["primary"]),
    )
