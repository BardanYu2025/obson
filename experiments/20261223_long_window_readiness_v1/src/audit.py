"""One sealed CPU check. No market network use, updates, or checkpoints."""

import os
import platform
import time
from pathlib import Path
from .identity import CFG, ROOT, verify, sha, emit
from .market import eligibility
from .questions import coverage, certified
from .checks import inspect_shapes


def main():
    start = time.monotonic()
    rev = verify()
    shape = inspect_shapes()
    print(
        "Artificial tensor and gradient checks finished",
        shape["linear_component"],
        flush=True,
    )
    data, cat, bars = eligibility(
        Path(os.environ["BABEL_DATA"]), Path(os.environ["BABEL_CACHE"])
    )
    questions = coverage(bars, cat)
    for key, stats in data["native"].items():
        assert stats["full"] == questions[key]["full"]
    support = {k: certified(questions, k) for k in CFG["periods"]}
    checks = dict(
        shape=len(shape["lengths"]) == 6,
        linear_component=shape["linear_component"]["rank"] == 2047,
        fp32=all(
            v["content_error"] < CFG["fp32_relative"] and v["decode_drift_bp"] < 0.001
            for v in shape["lengths"]
        )
        and all(v["worst_relative"] < CFG["fp32_relative"] for v in shape["roundtrip"]),
        primary=all(support[CFG["primary_period"]].values()),
    )
    decision = dict(
        checks=checks,
        design_supported=all(checks.values()),
        support=support,
        real_network_execution=False,
        real_weight_updates=0,
        synthetic_updates=0,
        launch=False,
        promotion=False,
    )
    for f, x in [
        ("shape", shape),
        ("market", data),
        ("questions", questions),
        ("decision", decision),
    ]:
        emit(f + ".json", x)
    r = ROOT / "reports/20261223_cpu"
    emit(
        "execution.json",
        dict(
            release=sha(ROOT / "release.json"),
            commit=rev,
            python=platform.python_version(),
            seconds=time.monotonic() - start,
            files={p.name: sha(p) for p in sorted(r.glob("*.json"))},
            **decision,
        ),
    )
    print(decision, flush=True)


if __name__ == "__main__":
    main()
