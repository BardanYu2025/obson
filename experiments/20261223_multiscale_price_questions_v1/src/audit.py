"""Predeclared no-fit arithmetic screen. Independent synthetic and market functions."""

import json
import platform
import time
import numpy as np
from .identity import CFG, emit, verify
from .market import inspect
from .queries import algebra


def main():
    t = time.monotonic()
    rev = verify()
    assert CFG["market_network"] is False and CFG["updates"] == 0
    arith = inspect()
    art = algebra()
    cases = [c for rows in art["cases"].values() for c in rows]

    def acceptable(c, name):
        return c[name]["maximum"] < 1e-3

    basic = all(
        c["raw_contrast"] < 1e-6
        and c["active_contrast"] > 1e-4
        and c["rank"] == 4
        and acceptable(c, "regular")
        for c in cases
    )
    stress = all(
        acceptable(c, "lower") and acceptable(c, "upper") for c in cases if c["n"] >= 8
    )
    coverage = {
        p: {
            label: all(t[label]["sufficient"] for t in v["full"].values())
            for label in ("older_wick_changes", "both_wicks_interact", "both_wicks_far")
        }
        for p, v in arith.items()
    }
    z = dict(
        commit=rev,
        capacity_only=True,
        corner_read=basic,
        read_generalizes_on_controls=stress,
        coverage=coverage,
        elapsed_s=time.monotonic() - t,
        real_weight_updates=0,
        synthetic_updates=0,
        gpu=False,
        market_network=False,
        promotion=False,
        python=platform.python_version(),
        numpy=np.__version__,
    )
    json.dumps([arith, art, z], allow_nan=False)
    emit("market.json", arith)
    emit("algebra.json", art)
    emit("decision.json", z)
    print(json.dumps(z, allow_nan=False))


if __name__ == "__main__":
    main()
