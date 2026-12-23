"""There is no optimization, execution of weights, or market access here."""

import json
import platform
import time
import numpy as np
import torch
from .identity import verify, emit, CFG
from .panels import inspect, relation, counterexamples


def suite(mode):
    probes = [
        relation(n, s, mode, b)
        for n in CFG["stress_sizes"]
        for s in CFG["family_scales"]
        for b in [False, True]
        if not b or n >= 4
    ]
    failures = counterexamples(mode)
    panels = [inspect(seed, mode) for seed in CFG["seeds"]]
    checks = dict(
        pair=all(all(p["checks"].values()) for p in panels),
        order=all(
            p["margin"] > 0 and p["back_error"] < CFG["atol"]
            for p in probes
            if not p["spike"]
        ),
        cancellation=all(
            failures[k] < CFG["atol"]
            for k in [
                "orthogonal_response",
                "uniform",
                "position_blind_error",
                "equivariance",
            ]
        ),
    )
    return dict(checks=checks, events=probes, stress=failures, panels=panels)


def main():
    start = time.monotonic()
    rev = verify()
    assert not CFG["market"] and CFG["updates"] == 0
    torch.set_num_threads(1)
    results = {m: suite(m) for m in ("softmax", "signed")}
    r = {
        m: [p["margin"] for p in t["events"] if p["scale"] == 1 and not p["spike"]]
        for m, t in results.items()
    }
    decision = dict(
        commit=rev,
        checks={m: t["checks"] for m, t in results.items()},
        basics=all(all(t["checks"].values()) for t in results.values()),
        unit_margin=r,
        unchanged_in_balanced_extension=max(r["signed"]) - min(r["signed"])
        < CFG["atol"],
        elapsed_s=time.monotonic() - start,
        updates=0,
        network_on_market=False,
        gpu=False,
        promotion=False,
        python=platform.python_version(),
        torch=str(torch.__version__),
        numpy=np.__version__,
    )
    json.dumps([results, decision], allow_nan=False)
    emit("details.json", results)
    emit("decision.json", decision)
    print(json.dumps(decision, allow_nan=False))


if __name__ == "__main__":
    main()
