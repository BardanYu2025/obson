"""Predeclared matched contrast. All rates are on decoded prices, never backup outputs."""

import numpy as np

from .identity import CFG


def blocked(rows, a, b):
    ids = np.array([r[3] for r in rows])
    x = np.asarray([a, b], float)
    if x.shape != (2, len(ids)) or not np.logical_and(x >= 0, x <= 1).all():
        raise ValueError("unmatched parents or invalid rates")
    blocks = np.unique(ids)
    mat = np.stack([x[:, ids == k].mean(1) for k in blocks])
    diff = mat[:, 1] - mat[:, 0]
    rng = np.random.default_rng(CFG["bootstrap_seed"])
    samples = rng.integers(len(mat), size=(CFG["draws"], len(mat)))
    return dict(
        blocks=blocks.tolist(),
        rates=mat.tolist(),
        means=mat.mean(0).tolist(),
        gain=float(diff.mean()),
        positive=int((diff > 0).sum()),
        interval=np.quantile(diff[samples].mean(1), [0.025, 0.975]).tolist(),
    )


def safety(v):
    key = f"prefix-{CFG['n']}"
    m = v["scores"][key]["model"]
    t = m["turns"]
    return dict(
        recent=m["near64"]["joint"],
        joint=m["joint"],
        length=m["length"],
        recall=t["all"]["recall"],
        one_tick=t["one_tick"]["recall"],
        false_or_missing=t["all"]["false_or_missing"],
        flat_false_or_missing=t["flat"]["false_or_missing"],
        upper=v["interventions"][key + "-upper"]["all_rate"],
        lower=v["interventions"][key + "-lower"]["all_rate"],
    )


def contrast(rows, a, b):
    if (
        a["seed"] != b["seed"]
        or a["steps"] != b["steps"]
        or (a["arm"], b["arm"]) != ("original", "distance")
    ):
        raise ValueError("unpaired run")
    primary = blocked(rows, a["earliest_at_last"], b["earliest_at_last"])
    panels = []
    adequate = True
    for r in (a, b):
        c = r["prefix_census"]
        count = c["oldest_questions_per_window"]
        k = CFG["n"] // 8
        if count != k * (k + 1) // 2:
            raise ValueError("distance coverage")
        panels.append(np.array(c["oldest_by_window"]) / count)
        decision = r["decision"]
        adequate &= decision["wick_support"] and all(
            v["adequate"] for v in decision["by_view"].values()
        )
    triangle = blocked(rows, *panels)
    x, y = safety(a), safety(b)
    shifts = {}
    for key, first in x.items():
        last = y[key]
        if first is None or last is None:
            adequate = False
            shifts[key] = None
        else:
            shifts[key] = (last - first) * (-1 if "false" in key else 1)
    return dict(
        primary=primary,
        all_far=triangle,
        adequate=adequate,
        original=x,
        distance=y,
        improvement_positive=shifts,
        gain=primary["interval"][0] > CFG["margin"] and triangle["gain"] > 0,
        protected=all(v is not None and v >= -CFG["margin"] for v in shifts.values()),
    )


def conclude(pairs):
    if set(pairs) != set(map(str, CFG["seeds"])):
        raise ValueError("Incomplete paired panel")
    if not all(x["adequate"] for x in pairs.values()):
        return "insufficient_support"
    if not all(x["gain"] for x in pairs.values()):
        return "no_consistent_gain"
    if not all(x["protected"] for x in pairs.values()):
        return "tradeoff"
    return "distance_helped"
