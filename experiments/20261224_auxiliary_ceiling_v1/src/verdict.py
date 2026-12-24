"""No checkpoint selection. Bootstrap draws are synthetic parents, never individual edits."""

import json
import sys
import torch
from pathlib import Path
from .run import ARMS, SEEDS, identity


def bound(a, b):
    g = torch.Generator().manual_seed(9268)
    indices = torch.randint(len(a), (2000, len(a)), generator=g)
    diff = b - a
    return float(torch.quantile(diff[indices].mean(1), 0.025))


def decide(path):
    seal = identity()
    result = {}
    for seed in SEEDS:
        m, arrays = {}, {}
        for arm in ARMS:
            loc = path / f"{arm}-{seed}"
            info = json.loads((loc / "metrics.json").read_text())
            assert info["arm"] == arm and info["seed"] == seed and info["seal"] == seal
            assert "Clean replay passed" in (path / f"{arm}-{seed}.log").read_text()
            f = [info[k] for k in ("init", "warm", "tape", "fixed", "parameters", "steps")]
            if arm == ARMS[0]:
                first = f
            assert f == first
            m[arm] = info["metrics"]
            arrays[arm] = torch.load(loc / "last.pt", map_location="cpu", weights_only=True)["scores"]
            if arm != ARMS[0]:
                for k in ("raw_joint", "raw_new", "joint_power"):
                    assert torch.equal(arrays[arm][k], arrays[ARMS[0]][k])
        for arm, comp in [
            ("levels", "price"),
            ("joint", "price"),
            ("joint", "levels"),
            ("bounded", "levels"),
            ("bounded", "price"),
        ]:
            b, a = m[comp], m[arm]
            lower = bound(arrays[arm]["state_joint"], arrays[comp]["state_joint"])
            checks = {
                "support": a["joint_parents"] >= 128 and min(a["order_support"]) >= 200,
                "joint": a["state"]["new_joint"] <= 0.90 * b["state"]["new_joint"] and lower > 0,
                "beaten_additive": a["state"]["new_joint"] <= 0.90,
                "trained": a["trained_joint"] <= 0.90,
                "ordinary": a["state"]["new_mse"] <= 1.02 * b["state"]["new_mse"],
                "order": a["state"]["order"] >= b["state"]["order"] + 0.02,
                "quote": a["quote"] >= b["quote"] - 0.02 and a["quote"] >= 0.50,
                "ends": all(a[k] <= 1.05 * b[k] for k in ("old_mae", "recent_mae")),
                "wick": all(
                    x[0] <= y[0] + 0.05 and x[1] <= y[1] + 0.05 and x[2] >= y[2] - 0.02
                    for x, y in zip(a["wick"], b["wick"])
                ),
                "turn": a["recall"] >= b["recall"] - 0.02 and a["false"] <= b["false"] + 0.01,
            }
            result[f"{seed}-{arm}-{comp}"] = {
                "checks": checks,
                "joint_lower": lower,
                "passed": all(checks.values()),
            }
        a, b = m["bounded"], m["joint"]
        result[f"{seed}-cost"] = {
            "quote_gain": a["quote"] - b["quote"],
            "mae_reduction": 1 - a["mae"] / b["mae"],
            "mitigated": a["quote"] >= b["quote"] + 0.05 and a["mae"] <= 0.75 * b["mae"],
            "retained_half_gain": a["state"]["new_joint"] <= (1 + b["state"]["new_joint"]) / 2
            and b["state"]["new_joint"] < 0.90,
        }
    result["keep_joint"] = all(v["passed"] for k, v in result.items() if "-joint-" in k)
    result["keep_levels"] = all(v["passed"] for k, v in result.items() if "-levels-price" in k)
    result["keep_bounded"] = all(
        result[f"{s}-bounded-{b}"]["passed"] for s in SEEDS for b in ("levels", "price")
    )
    result["limited_finding"] = all(
        result[f"{s}-cost"]["mitigated"] and result[f"{s}-cost"]["retained_half_gain"] for s in SEEDS
    )
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(decide(Path(sys.argv[1])), indent=2))
