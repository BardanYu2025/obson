"""Paired intervals over independent artificial parents. Hard stops, no checkpoint selection."""

from pathlib import Path
import hashlib
import json
import sys
import numpy as np


def ci(x):
    # Paired differences: two-sided 99 percent large-sample intervals, conditional on calibration.
    m = x.mean()
    r = 2.576 * x.std(ddof=1) / len(x) ** 0.5
    return [float(m), float(m - r), float(m + r)]


def check(src, seed):
    logs = json.loads((src / f"seed-{seed}.json").read_text())
    assert (
        len({entry["start"] for entry in logs})
        == len({entry["stream"] for entry in logs})
        == 1
    )
    data = np.load(src / f"seed-{seed}.npz")
    assert len(logs) == 3
    for i, entry in enumerate(logs):
        tag = entry["arm"]
        trace = data[tag + "_trace"]
        assert entry["steps"] == len(trace) == 768 and np.isfinite(trace).all()
        assert (
            hashlib.sha256((src / f"{seed}-{tag}.pt").read_bytes()).hexdigest()
            == entry["archive"]
        )
        for k, v in entry["curve"]["768"].items():
            if tag + "_" + k in data:
                assert abs(data[tag + "_" + k].mean() - v) < 1e-9
        for grad in entry["audit"].values():
            assert [g > 0 for g in grad] == [True, i > 0, i > 0, i > 1]
    out = {}
    for arm in ("price", "context", "joint"):
        tests = {}
        for key in ("size", "sign", "linear_sign", "linear_size"):
            y = data[arm + "_" + key]
            assert len(y) == 4096
            tests[key] = ci(y)
            for baseline in ("init", "price", "context", "fixed"):
                ref = (
                    data[baseline + "_" + key]
                    if baseline != "fixed"
                    else data[
                        arm
                        + "_"
                        + (
                            "fixed_" + key[7:]
                            if key.startswith("linear_")
                            else key + "_fixed"
                        )
                    ]
                )
                tests[key + "_vs_" + baseline] = ci(y - ref)
        out[arm] = tests

    def eligible(arm):
        v = out[arm]
        c = next(entry for entry in logs if entry["arm"] == arm)["curve"]["768"]
        return dict(
            crossover=v["size"][0] >= 0.55 and v["size"][1] > 0.50,
            transfer=v["linear_size_vs_init"][0] >= 0.05
            and v["linear_size_vs_init"][1] > 0,
            protect=v["linear_sign_vs_init"][1] >= -0.02,
            price=c["price_mse"] < c["price_zero"],
            delta=c["delta_mse"] < c["delta_zero"],
            bytes=c["bytes"] <= 3072,
        )

    gates = {arm: eligible(arm) for arm in ("context", "joint")}
    s = out["joint"]["size_vs_context"]
    extra = (
        s[0] >= 0.03 and s[1] > 0 and out["joint"]["linear_sign_vs_context"][1] >= -0.02
    )
    return dict(results=out, checks=gates, added=extra)


def decide(src, market):
    cases = [check(src, k) for k in (103, 104)]
    m = json.loads((market / "market.json").read_text())
    enough = (
        m["products"] >= 30
        and m["count"] >= 2000
        and m["blocks"] >= 20
        and m["effective"] >= 16
    )
    math = (
        m["max_abs"] <= 0.00500001
        and m["turn_recall"] >= 0.99
        and m["false_rate"] <= 0.001
        and m["stable"] >= 0.99
    )
    signal = m["interval"][0][0] > 0.5 and m["interval"][0][2] > 0
    choices = {
        a: all(all(x["checks"][a].values()) for x in cases)
        for a in ("context", "joint")
    }
    gain = all(x["added"] for x in cases)
    decision = enough and math and signal and any(choices.values())
    return dict(
        synthetic=cases,
        market_coverage=enough,
        grid=math,
        market_signal=signal,
        choices=choices,
        joint_advantage=gain,
        mechanism_only=decision,
    )


if __name__ == "__main__":
    result = decide(Path(sys.argv[1]), Path(sys.argv[2]))
    (Path(sys.argv[1]) / "decision.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print({k: v for k, v in result.items() if k != "synthetic"})
