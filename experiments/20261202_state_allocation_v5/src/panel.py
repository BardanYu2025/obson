"""Immutable development endpoints for the 64-return direction diagnostic."""

from collections import Counter

import numpy as np
import torch

from .common import ROOT, digest, read_json
from .dataset import snapshot
from .metrics import direction
from .objective import readings
from .views import sample

PANEL = ROOT / "configs/direction_panel.json"
NATURAL_PANEL = ROOT / "configs/direction_natural.json"
CLASSES = (-1, 0, 1)


def direction_labels(shard, indices):
    path = np.log(shard.bars[0]["v"][:, 3])
    windows = np.lib.stride_tricks.sliding_window_view(path, 65)
    labels = np.empty(len(indices), dtype=np.int8)
    for start in range(0, len(indices), 4096):
        block = windows[indices[start : start + 4096] - 64]
        travel = np.abs(np.diff(block, axis=1)).sum(1)
        net = block[:, -1] - block[:, 0]
        labels[start : start + len(block)] = np.select(
            [(travel > 0) & (2 * net >= travel), (travel > 0) & (-2 * net >= travel)],
            [1, -1],
            default=0,
        )
    return labels


def description_direction(description):
    net, efficiency = description[6:8]
    if not np.isfinite([net, efficiency]).all():
        return None
    return int(np.sign(net)) if efficiency >= 0.5 else 0


def score(rows, predictions):
    if len(rows) != len(predictions):
        raise ValueError("Direction predictions do not align with panel")
    confusion = np.zeros((3, 3), dtype=int)
    missing = np.zeros(3, dtype=int)
    for row, pred in zip(rows, predictions):
        i = CLASSES.index(row["truth"])
        if pred is None:
            missing[i] += 1
        else:
            confusion[i, CLASSES.index(pred)] += 1
    support = confusion.sum(1) + missing
    recalls = [
        float(v / n) if n else None for v, n in zip(confusion.diagonal(), support)
    ]
    return {
        "classes": list(CLASSES),
        "support": support.tolist(),
        "confusion": confusion.tolist(),
        "nonfinite": missing.tolist(),
        "recall": recalls,
        "macro_recall": float(np.mean(recalls)) if all(support) else None,
    }


def panel_rows(corpus, path=PANEL):
    spec = read_json(path)
    records = {r["id"]: r for r in snapshot()["files"]}
    included = {g[0] for g in corpus.groups}
    rows = []
    occupancy = {}
    unique = set()
    natural = spec.get("design") == "stratified_uniform_minutes"
    for row in spec["rows"]:
        sid, end = row["source"], row["row"]
        if sid not in included:
            continue
        src = records[sid]
        sh = corpus.shard(sid)
        interval = [int(sh.time[end - 64]), int(sh.time[end])]
        price = sh.bars[0]["v"][end - 64 : end + 1, 3]
        if (
            end < 64
            or not sh.flags[end, 5]
            or sh.flags[end, 0] != 2
            or row["symbol"] != src["symbol"]
            or row["contract"] != src["contract"]
            or row["product"] != src["product"]
            or row["sha256"] != src["sha256"]
            or interval != row["start_end_minutes_shanghai"]
            or row["week"] != (int(sh.trade_day[end]) + 3) // 7
            or direction(np.log(price)) != row["truth"]
        ):
            raise ValueError(
                f"Direction panel source, split, or label mismatch at {sid}/{end}"
            )
        seen = occupancy.setdefault(src["symbol"], [])
        if (sid, end) in unique:
            raise ValueError("Duplicate direction-panel endpoint")
        unique.add((sid, end))
        if not natural and any(interval[0] <= b and interval[1] >= a for a, b in seen):
            raise ValueError("Overlapping direction cases on the same contract")
        seen.append(interval)
        rows.append(row)
    if len(spec["rows"]) != 384 or Counter(r["truth"] for r in spec["rows"]) != {
        -1: 128,
        0: 128,
        1: 128,
    }:
        raise ValueError("Direction panel class allocation changed")
    if len(included) == len(records) and len(rows) != 384:
        raise ValueError("Incomplete direction panel for full snapshot")
    return rows


def panel_score(rows, predictions, path):
    result = score(rows, predictions)
    if path != NATURAL_PANEL:
        return result
    pop = read_json(path)["population"]
    if min(result["support"]) == 0:
        raise ValueError("Natural-frequency estimates require all three strata")
    weights = np.array(
        [pop[str(c)] / count for c, count in zip(CLASSES, result["support"])]
    )
    expanded = np.asarray(result["confusion"]) * weights[:, None]
    result.update(
        population=pop,
        minute_weights=weights.tolist(),
        estimated_confusion_minutes=expanded.tolist(),
        estimated_failed_minutes=(np.array(result["nonfinite"]) * weights).tolist(),
        minute_accuracy=float(expanded.trace() / sum(pop.values())),
    )
    return result


@torch.no_grad()
def score_state(model, corpus, stats, rows, path=PANEL):
    model.eval()
    a, d = [], []
    for r in rows:
        s = sample(corpus.shard(r["source"]), r["row"], stats)
        z = model.encode(s)
        desc = (
            model.describe(model.condition(z))[0].double().cpu().numpy() * stats["d_sd"]
            + stats["d_mu"]
        )
        ix = np.flatnonzero(s.period == 0)[-65:]
        if len(ix) != 65 or not np.array_equal(s.previous[ix[1:]], ix[:-1]):
            raise ValueError("Direction decoder lacks the selected 64 valid links")
        post, _, _ = readings(model, z, s, ix)
        logprice = post[:, 0].cpu().numpy()
        a.append(description_direction(desc))
        d.append(direction(logprice) if np.isfinite(logprice).all() else None)
    return {
        "panel_sha256": digest(path),
        "description": panel_score(rows, a, path),
        "history": panel_score(rows, d, path),
        "cases": [
            {
                "source": r["source"],
                "row": r["row"],
                "truth": r["truth"],
                "description": x,
                "history": y,
            }
            for r, x, y in zip(rows, a, d)
        ],
    }
