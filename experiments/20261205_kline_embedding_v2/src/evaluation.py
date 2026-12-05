"""Every promotion statistic is calculated from the same unrounded OHLC array."""

import math
import numpy as np
import torch

from .dataset import snapshot
from .data import make_input, minute_rows, panel, tensor_batch
from .views import sample
from .price_metrics import metrics, block_metrics


def score(price, truth, wall, anchor, tick, weeks, design):
    result = metrics(price, truth, wall, anchor, tick, weeks, design)
    result.update(block_metrics(price, truth, wall, weeks, tick))
    passed = (np.abs(price - truth) <= tick[:, None, None]).all(2)
    result["bars"] = passed.size
    result["four_hits"] = int(passed.sum())
    result["four_by_week"] = {
        str(int(w)): [int(passed[weeks == w].size), int(passed[weeks == w].sum())]
        for w in np.unique(weeks)
    }
    return result


def compare(a, b, cfg):
    if (a["windows"], a["bars"]) != (b["windows"], b["bars"]):
        raise ValueError("Different prices or support")
    ia, ib = a["interior"], b["interior"]
    wins = 0
    eligible = 0
    for w, (n, hits) in ib["weekly"].items():
        if (
            n != ia["weekly"][w][0]
            or a["four_by_week"][w][0] != b["four_by_week"][w][0]
        ):
            raise ValueError("Unmatched paired week")
        if n >= cfg["min_week_support"]:
            eligible += 1
            wins += int(
                ia["weekly"][w][1] > hits
                and a["four_by_week"][w][1] > b["four_by_week"][w][1]
            )
    gains = [a["four_hits"] - b["four_hits"], ia["hits"] - ib["hits"]]
    thresholds = [math.ceil(cfg["min_gain"] * n) for n in (a["bars"], ib["turns"])]
    gates = {
        "price_and_turn": all(x >= y for x, y in zip(gains, thresholds)),
        "weeks": eligible >= cfg["min_weeks"]
        and wins >= math.ceil(eligible * cfg["min_week_fraction"]),
        "precision": ia["hits"] / max(1, ia["called"])
        >= ib["hits"] / max(1, ib["called"]) - 0.02,
        "flat": a["flat_false"] <= b["flat_false"] + 0.02,
        "level": a["level_rmse_bp"] <= 1.05 * b["level_rmse_bp"],
        "four_mae": all(x <= 1.05 * y for x, y in zip(a["price_mae"], b["price_mae"])),
    }
    for k in ("interior", "seam"):
        if a[k]["turns"] != b[k]["turns"]:
            raise ValueError("Turn denominators differ")
        gates[k + "_false"] = a[k]["false"] - b[k]["false"] <= 0.05 * b[k]["turns"]
    limits = cfg["absolute_gate"]
    gates.update(
        absolute_four=max(a["price_over_flat"]) <= limits["max_price_ratio"],
        absolute_span=a["span_fraction"] >= limits["min_span_fraction"],
        absolute_rho=a["correlation"] >= limits["min_correlation"],
        absolute_direction=a["direction"] >= limits["min_direction_recall"],
    )
    return {
        "gains": gains,
        "thresholds": thresholds,
        "wins": wins,
        "weeks": eligible,
        "checks": gates,
        "pass": all(gates.values()),
    }


def decide(scores, baseline, cfg):
    paired = {}
    for seed in map(str, cfg["seeds"]):
        dense, moe = (scores[arm + "-" + seed] for arm in cfg["arms"])
        paired[seed] = {
            "dense": compare(dense, baseline[seed], cfg),
            "moe": compare(moe, baseline[seed], cfg),
            "moe_vs_dense": compare(moe, dense, cfg),
        }

    def passes(key):
        return all(q[key]["pass"] for q in paired.values())

    if passes("moe") and (not passes("dense") or passes("moe_vs_dense")):
        winner = "moe"
    elif passes("dense"):
        winner = "dense"
    else:
        winner = "fixed-P3"
    return {
        "decision": winner,
        "per_seed": paired,
        "independent_confirmation": False,
        "automatic_extension": False,
    }


@torch.no_grad()
def evaluate(model, corpus, stats, design, device, panels=None, split=1):
    model.eval()
    panels = panel() if panels is None else panels
    rows = []
    predictions = []
    states = []
    for sid, end, week in panels["decision"]:
        sh = corpus.shard(sid)
        if sh.flags[end, 0] != split or int((sh.trade_day[end] + 3) // 7) != week:
            raise ValueError("Sealed development address changed")
        s = sample(sh, end, stats)
        idx = minute_rows(s)
        if not np.isfinite(s.target[idx, 0]).all():
            raise ValueError("Lost price support")
        rows.append(
            (
                sid,
                end,
                week,
                s.anchor,
                panels["tick_by_source"][str(sid)],
                int(sh.time[end]),
                s.geom[idx, 3],
                s.physical[idx, :4],
            )
        )
        batch = tensor_batch([make_input(s, sh, end)], device)
        z, _ = model.encode(batch)
        stored = z.float().cpu().numpy().copy()
        query = batch["query"]
        del batch, z
        out = model.prices(
            torch.from_numpy(stored).to(device),
            query,
            torch.tensor([s.anchor], device=device, dtype=torch.float64),
        )
        predictions.append(out[0].cpu().numpy())
        states.append(stored[0])
    keys = (
        "source",
        "row",
        "week",
        "anchor",
        "tick",
        "endpoint_minute",
        "wall",
        "truth",
    )
    data = {key: np.asarray(v) for key, v in zip(keys, zip(*rows))}
    data.update(price=np.stack(predictions), state=np.stack(states))
    result = score(
        data["price"],
        data["truth"],
        data["wall"],
        data["anchor"],
        data["tick"],
        data["week"],
        design,
    )
    result["slices"] = slices(data, [r["product"] for r in snapshot()["files"]])
    model.train()
    return result, data


def slices(data, products):
    """Diagnostic strata never enter the selection rule."""
    truth, price = data["truth"], data["price"]
    tick = data["tick"][:, None, None]
    errors = np.abs(price - truth) / tick
    hit = (np.abs(price - truth) <= tick).all(2)
    changes = np.diff(truth[:, :, 3], axis=1)
    pred = np.diff(price[:, :, 3], axis=1)
    linked = np.diff(data["wall"], axis=1) == 1
    t = np.sign(changes) * linked
    p = np.sign(pred) * linked
    turns = t[:, :-1] * t[:, 1:] < 0
    calls = p[:, :-1] * p[:, 1:] < 0
    match = turns & calls & (t[:, 1:] == p[:, 1:])
    ticks_span = np.ptp(truth[:, :, 3], axis=1) / data["tick"]
    prod = np.asarray([products[int(sid)] for sid in data["source"]])

    def summarise(which, lo=0, hi=64):
        area = hit[which, lo:hi]
        v = errors[which, lo:hi]
        # Triple j has its central minute at j+1, including bucket edges.
        center = slice(max(0, lo - 1), min(match.shape[1], hi - 1))
        return {
            "windows": int(which.sum()),
            "bars": area.size,
            "four_hits": int(area.sum()),
            "mae_ticks": v.mean((0, 1)).tolist() if area.size else None,
            "true_turns": int(turns[which, center].sum()),
            "hits": int(match[which, center].sum()),
            "calls": int(calls[which, center].sum()),
            "center_four_and_turn_hits": int(
                (match[which, center] & hit[which, 1:-1][:, center]).sum()
            ),
        }

    all_rows = np.ones(len(truth), dtype=bool)
    return {
        "product": {name: summarise(prod == name) for name in np.unique(prod)},
        "age": {
            name: summarise(all_rows, lo, hi)
            for name, lo, hi in (("1-16", 48, 64), ("17-32", 32, 48), ("33-64", 0, 32))
        },
        "wall_gap": {
            str(gap): summarise((~linked).any(1) == gap) for gap in (False, True)
        },
        "span_ticks": {
            name: summarise(which)
            for name, which in (
                ("up_to_8", ticks_span <= 8),
                ("8_to_32", (ticks_span > 8) & (ticks_span <= 32)),
                ("above_32", ticks_span > 32),
            )
        },
    }
