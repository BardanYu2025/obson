"""A bounded representability audit. No fitted parameters or market inference."""

import json
import time
import platform
import numpy as np
import torch
from .identity import verify, CFG, emit
from .coverage import inspect
from .witness import (
    flat_check,
    witness,
    rolling,
    contrast,
    impulse,
    operators,
    blind_gap,
)


def panel(seed, n, width):
    f = witness(seed, n, width)
    return dict(
        seed=seed,
        operators=operators(seed, f),
        roll=rolling(f, CFG["path_seed"]),
        wick=impulse(f, CFG["path_seed"]),
        interaction=contrast(f),
        blind=blind_gap(f),
    )


def check(p):
    eps = CFG["exact_tol"]
    a, b = p["interaction"]
    x = p["blind"]["masked_branch_only"]
    y = p["blind"]["shared"]
    w = p["wick"]
    o = p["operators"]["aligned"]
    return dict(
        gram=o["worst_adjoint_error"] <= CFG["gram_tol"],
        fp64=p["roll"]["max_fp64_bp"] <= eps,
        isolated_wick=w["context_stable"]
        and abs(w["upper_change"] - 0.2) <= eps
        and w["other_max"] <= eps,
        price_tie=max(a["price_error"], b["price_error"]) <= eps,
        interaction=a["contrast_norm"] <= eps and min(b["signed_margins"]) > 0.75,
        masked_switch=max(
            x["clean_error"],
            y["clean_error"],
            x["predictable_blind"],
            y["predictable_blind"],
            y["predictable_clean"],
            abs(x["predictable_clean"] - 1),
        )
        <= eps,
        randomized=all(
            abs(t["randomized_blind"] - 2) <= eps and t["randomized_best_midpoint"] == 1
            for t in (x, y)
        ),
    )


def main():
    start = time.monotonic()
    rev = verify()
    assert CFG["real_network"] is False and CFG["updates"] == 0
    torch.set_num_threads(1)
    market = inspect()
    flat = [flat_check(i) for i in CFG["rank_examples"]]
    results = [panel(s, CFG["cap"], CFG["record"] - 2) for s in CFG["formal_seeds"]]
    checks = [check(p) for p in results]
    ok = all(
        p["plain_rank"] <= p["d"]
        and max(p["max_vs_mean"], p["cancel_two_positions"]) <= CFG["flat_tol"]
        for p in flat
    )
    detail = dict(
        commit=rev,
        checks=checks,
        flat_check=ok,
        algebra_verified=ok and all(all(b.values()) for b in checks),
        gpu=False,
        weight_updates=0,
        network_on_market=False,
        promotion=False,
        cpu_seconds_elapsed=time.monotonic() - start,
        python=platform.python_version(),
        numpy=np.__version__,
        torch=str(torch.__version__),
    )
    # Validate all JSON prior to writing any output.
    for t in (market, flat, results, detail):
        json.dumps(t, allow_nan=False)
    emit("market.json", market)
    emit("witness.json", dict(flat=flat, frames=results))
    emit("decision.json", detail)
    print(json.dumps(detail, allow_nan=False))


if __name__ == "__main__":
    main()
