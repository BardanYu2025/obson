"""All calls and diagnostics are computed from unrounded reconstructed OHLC."""

import math
import numpy as np

from .price_metrics import metrics, block_metrics


def timing(price, truth, wall):
    def labels(x):
        moves = np.diff(x[:, :, 3].reshape(-1, 4, 16), axis=-1)
        return np.where(
            moves[:, :, :-1] * moves[:, :, 1:] < 0, np.sign(moves[:, :, :-1]), 0
        )

    t, c = labels(truth), labels(price)
    linked = np.diff(wall.reshape(-1, 4, 16), axis=-1) == 1
    ok = linked[:, :, :-1] & linked[:, :, 1:]
    observed = ((t != 0) & (t == c) & ok).sum((1, 2))
    size = ok.sum(-1).clip(1)
    expected = sum(
        (((t == s) & ok).sum(-1) * ((c == s) & ok).sum(-1) / size).sum(1)
        for s in (-1, 1)
    )
    return dict(
        observed=int(observed.sum()),
        random_location_expected=float(expected.sum()),
        excess=float(observed.sum() - expected.sum()),
    )


def score(p, t, w, a, tick, weeks):
    s = metrics(p, t, w, a, tick, weeks, {"absolute_gate": {"span_band": [0.7, 1.3]}})
    s.update(block_metrics(p, t, w, weeks, tick))
    correct = (np.abs(p - t) <= tick[:, None, None]).all(2)
    s["bars"] = int(correct.size)
    s["four"] = int(correct.sum())
    s["four_by_week"] = {
        str(int(wk)): int(correct[weeks == wk].sum()) for wk in np.unique(weeks)
    }
    s["timing_null"] = timing(p, t, w)
    return s


def gain(a, b):
    x, y = a["interior"], b["interior"]
    if (x["turns"], a["bars"]) != (y["turns"], b["bars"]):
        raise ValueError("Unpaired support")
    weeks = [k for k, v in y["weekly"].items() if v[0] >= 40]
    win = sum(x["weekly"][k][1] > y["weekly"][k][1] for k in weeks)

    def strong(v):
        return v["hits"] - v["price_at_turn"]["hits_with_either_leg_below_half_tick"]

    tests = dict(
        turns=x["hits"] - y["hits"] >= math.ceil(0.05 * y["turns"]),
        amplitude=strong(x) > strong(y),
        precision=x["hits"] / max(1, x["called"])
        >= y["hits"] / max(1, y["called"]) - 0.02,
        flat=a["flat_false"] <= b["flat_false"] + 0.02,
        weeks=len(weeks) >= 8 and win >= math.ceil(2 * len(weeks) / 3),
        four_preserved=a["four"] >= b["four"] - math.floor(0.01 * b["bars"]),
    )
    for part in ("interior", "seam"):
        tests[part + "_false"] = (
            a[part]["false"] - b[part]["false"] <= 0.05 * b[part]["turns"]
        )
    return dict(
        pass_all=all(tests.values()),
        tests=tests,
        winning_weeks=win,
        weeks=len(weeks),
        turns=x["hits"] - y["hits"],
        false=x["false"] - y["false"],
        strong=strong(x) - strong(y),
        four=a["four"] - b["four"],
        four_plus_five_points=a["four"] - b["four"] >= math.ceil(0.05 * b["bars"]),
    )


def decisions(scores):
    comparisons = {}
    for pair in [
        ("state", "original"),
        ("state", "wrong_window"),
        ("tokens", "original"),
        ("tokens", "state"),
        ("tokens", "misaligned"),
    ]:
        k, b = pair
        comparisons[k + "_vs_" + b] = gain(scores[k], scores[b])
    return comparisons


def verdict(runs):
    result = {}
    for name in ("P3", "MoE"):

        def passed(key):
            return all(
                runs[f"{name}-{seed}"]["comparisons"][key]["pass_all"]
                for seed in (42, 43)
            )

        recover = passed("state_vs_original") and passed("state_vs_wrong_window")
        extra = all(
            passed("tokens_vs_" + c) for c in ("original", "state", "misaligned")
        )
        if recover and extra:
            decision = "both_readout_and_aggregation"
        elif recover:
            decision = "information_readable_from_saved_state"
        elif extra:
            decision = "aligned_prepool_tokens_improve_readability"
        else:
            decision = "inconclusive_stop"
        result[name] = dict(
            decision=decision, state_rescue=recover, aligned_token_gain=extra
        )
    return result
