"""Absolute reconstruction gates, always evaluated on the complete truth denominator."""

from pathlib import Path
import html
import json

import numpy as np
import torch

from .common import ROOT, atomic, identity, json_file, read_json
from .metrics import paired_evaluation, prices
from .objective import readings
from .path_loss import eligible_slots
from .views import sample

STUDY = read_json(ROOT / "configs/study.json")
PANEL = read_json(ROOT / "configs/validation.json")


def score_window(data):
    use = (data["period"] == 0) & (data["age"] >= 1) & (data["age"] <= 64)
    use &= np.isfinite(data["truth"][:, 0]) & np.isfinite(data["physical"][:, :4]).all(
        1
    )
    truth = data["physical"][use, :4]
    if len(truth) != 64:
        return {"eligible_slots": len(truth)}
    if not np.array_equal(data["age"][use], np.arange(64, 0, -1)):
        raise ValueError("History address sequence changed")
    times = data["geom"][use, 3]
    anchor = float(data["anchor"])
    result = {"eligible_slots": 64}
    for key in ("deployed", "before_correction"):
        predicted = prices(data[key][use], anchor)
        op, hi, lo, c = predicted.T
        if (
            not np.isfinite(predicted).all()
            or np.any(predicted <= 0)
            or np.any(hi < np.maximum(op, c))
            or np.any(lo > np.minimum(op, c))
        ):
            raise ValueError("Invalid reconstructed OHLC at an eligible address")
        actual = truth[:, 3]
        span = np.ptp(actual)
        variation = np.ptp(c)
        adj = np.diff(times) == 1
        up = adj & (np.diff(actual) > 0)
        down = adj & (np.diff(actual) < 0)
        result[key] = {
            "model_error": np.abs(predicted / truth - 1).mean(0).tolist(),
            "flat_error": np.abs(anchor / truth - 1).mean(0).tolist(),
            "span": float(variation / span) if span else None,
            "correlation": (float(np.corrcoef(actual, c)[0, 1]) if variation else 0.0)
            if span
            else None,
            "up": int(up.sum()),
            "down": int(down.sum()),
            "up_hits": int((np.diff(c)[up] > 0).sum()),
            "down_hits": int((np.diff(c)[down] < 0).sum()),
        }
    return result


def aggregate(windows, key="deployed"):
    rows = [r[key] for r in windows if r["eligible_slots"] == 64]
    nonflat = [r for r in rows if r["span"] is not None]
    up = sum(r["up"] for r in rows)
    down = sum(r["down"] for r in rows)
    if not nonflat or not up or not down:
        return None
    flat = np.mean([r["flat_error"] for r in rows], axis=0)
    if np.any(flat <= 0):
        return None
    ratios = np.mean([r["model_error"] for r in rows], axis=0) / flat
    gate = STUDY["gate"]
    fraction = float(
        np.mean(
            [gate["span_lower"] <= r["span"] <= gate["span_upper"] for r in nonflat]
        )
    )
    rho = float(np.median([r["correlation"] for r in nonflat]))
    recall = (
        sum(r["up_hits"] for r in rows) / up + sum(r["down_hits"] for r in rows) / down
    ) / 2
    return {
        "complete": len(rows),
        "nonflat": len(nonflat),
        "up": up,
        "down": down,
        "ohlc_to_flat": ratios.tolist(),
        "span_fraction": fraction,
        "median_span": float(np.median([r["span"] for r in nonflat])),
        "correlation": rho,
        "balanced_recall": recall,
        "passes": [
            bool(max(ratios) <= gate["price_ratio_max"]),
            fraction >= gate["span_fraction_min"],
            rho >= gate["correlation_min"],
            recall >= gate["balanced_recall_min"],
        ],
    }


def sample_plot(path, data, address):
    take = (data["period"] == 0) & (data["age"] > 0) & (data["age"] <= 64)
    truth = data["physical"][take, 3]
    close = prices(data["deployed"][take], float(data["anchor"]))[:, 3]
    if len(truth) != 64 or not np.isfinite(truth).all():
        raise ValueError("Plot address lacks its locked price support")
    low, high = min(truth.min(), close.min()), max(truth.max(), close.max())
    gap = max(high - low, 1e-12)
    split = np.flatnonzero(np.diff(data["geom"][take, 3]) != 1) + 1
    body = []
    for label, color, series in [
        ("真实收盘", "#175c80", truth),
        ("模型重建", "#b44a15", close),
    ]:
        for group in np.split(np.arange(64), split):
            points = " ".join(
                f"{80 + i * 9},{210 - 155 * (series[i] - low) / gap:.2f}" for i in group
            )
            body.append(
                f'<polyline aria-label="{label}" points="{points}" fill="none" stroke="{color}" stroke-width="2"/>'
            )
    title = html.escape(
        f"{address['exchange_trade_day']} · source {address['source']} / row {address['row']}"
    )
    with atomic(path) as tmp:
        tmp.write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 690 245"><rect width="100%" height="100%" fill="white"/><g font-family="sans-serif" font-size="14"><text x="12" y="22">{title}</text><text x="410" y="22" fill="#175c80">真实收盘</text><text x="520" y="22" fill="#b44a15">模型重建</text><text x="8" y="60">{high:.5g}</text><text x="8" y="212">{low:.5g}</text><text x="80" y="236">前 64 根</text><text x="582" y="236">前 1 根</text></g>{"".join(body)}</svg>'
        )


def guard_metrics(rows, summary):
    if (
        summary["unavailable_tasks"]
        or summary["failed_blocks"]
        or any(summary["failed_price_queries"])
    ):
        raise ValueError("Incomplete validation or failed price reads")
    groups = [[r for r in rows if r["task"] == t] for t in range(3)]
    if list(map(len, groups)) != [128, 128, 384]:
        raise ValueError("Unexpected three-task validation support")
    values = {"R": summary["R"], "description": summary["A_trained_mse"]}
    support = {
        "history": [
            [x is not None for x in r["R_terms"]["deployed"]] for r in groups[0]
        ]
    }
    for field in ("current_body", "upper", "lower"):
        if any(r["protection_failures"][field] for r in groups[0]):
            raise ValueError("Failed protected field: " + field)
        v = [r["protection"][field] for r in groups[0]]
        support[field] = [x is not None for x in v]
        values[field] = np.mean([x for x in v if x is not None])
    if any(r["field_failures"][0] for r in groups[1]):
        raise ValueError("Failed masked close")
    v = [r["absolute"][0] for r in groups[1]]
    support["mask"] = [x is not None for x in v]
    values["mask_close"] = np.mean([x for x in v if x is not None])
    if any(x is None or not np.isfinite(x) for x in values.values()):
        raise ValueError("Undefined validation safeguard")
    return {k: float(v) for k, v in values.items()}, identity(support)


def exchange_learned(arm, own, donor):
    if arm == "P2":
        return donor
    if arm == "P3":
        return np.concatenate((own[:160], donor[160:]))
    raise ValueError(arm)


@torch.no_grad()
def state_diagnostic(model, corpus, stats, states, windows):
    matched, exchanged, paired = [], [], []
    for a, b in PANEL["learned_state_exchange_pairs"]:
        for i, j in ((a, b), (b, a)):
            address = PANEL["cases"][i]
            s = sample(corpus.shard(address["source"]), address["row"], stats)
            ix = eligible_slots(s)
            z = exchange_learned(model.arm, states[i], states[j])
            post, prior, _ = readings(
                model, model.encoder.terminal.new_tensor(z[None]), s, ix
            )
            scored = score_window(
                {
                    "period": s.period[ix],
                    "age": s.age[ix],
                    "truth": s.target[ix],
                    "physical": s.physical[ix],
                    "geom": s.geom[ix],
                    "anchor": s.anchor,
                    "deployed": post.cpu().numpy(),
                    "before_correction": prior.cpu().numpy(),
                }
            )
            matched.append(windows[i])
            exchanged.append(scored)
            paired.append({"address": i, "donor": j, "exchanged": scored})
    return {
        "paired_windows": paired,
        "matched": aggregate(matched),
        "exchanged": aggregate(exchanged),
    }


def monitor(model, corpus, stats, folder):
    folder = Path(folder)
    rows = []
    summary = paired_evaluation(
        model, corpus, stats, 1, 128, rows.append, folder / "queries"
    )
    clean = [r for r in rows if r["task"] == 0]
    if len(clean) != len(PANEL["cases"]):
        raise ValueError("Validation panel length changed")
    windows, states = [], []
    for i, (row, address) in enumerate(zip(clean, PANEL["cases"])):
        if any(
            row[k] != address[k]
            for k in ("source", "row", "market_week", "minute_start_shanghai")
        ):
            raise ValueError("Validation address changed")
        with np.load(
            folder / "queries" / f"{i:04d}-{row['source']}-{row['row']}.npz",
            allow_pickle=False,
        ) as data:
            result = score_window(data)
            states.append(data["state"])
            if result["eligible_slots"] != address["true_eligible_slots"]:
                raise ValueError("Raw price eligibility changed")
            if result["eligible_slots"] == 64 and (
                (result["deployed"]["span"] is not None)
                != address["true_close_nonconstant"]
            ):
                raise ValueError("Underlying price variation changed")
            windows.append(result)
            if i in PANEL["plot_original_indices"]:
                sample_plot(folder / f"example-{i}.svg", data, address)
    guards, support = guard_metrics(rows, summary)
    with atomic(folder / "tasks.jsonl") as p:
        with p.open("w") as stream:
            for row in rows:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
    json_file(folder / "windows.json", windows)
    result = {
        "deployed": aggregate(windows),
        "before_correction": aggregate(windows, "before_correction"),
        "guards": guards,
        "support": support,
        "summary": summary,
        "learned_state_exchange": state_diagnostic(
            model, corpus, stats, states, windows
        ),
    }
    if (
        result["deployed"] is None
        or result["deployed"]["complete"] != PANEL["complete"]
    ):
        raise ValueError("Insufficient validation price support")
    json_file(folder / "metrics.json", result)
    return result


def assess(results, references):
    if set(results) != set(references) or len(results) != 4:
        raise ValueError("Both architectures and both seeds are required")
    safeguarded, counts, worst = True, [], 0.0
    for key, r in results.items():
        ref = references[key]
        if r["support"] != ref["support"] or set(r["guards"]) != set(ref["guards"]):
            raise ValueError("Guard support changed")
        safeguarded &= all(
            v <= STUDY["gate"]["guard_ratio_max"] * ref["guards"][k]
            for k, v in r["guards"].items()
        )
        counts.append(sum(r["deployed"]["passes"]))
        worst = max(worst, max(r["deployed"]["ohlc_to_flat"]))
    return {
        "safeguarded": bool(safeguarded),
        "weakest_gate_count": min(counts),
        "worst_price_ratio": worst,
        "pass": bool(safeguarded and min(counts) == 4),
    }


def select(assessments):
    eligible = [key for key, v in assessments.items() if v["safeguarded"]]
    if not eligible:
        return None
    passed = [key for key in eligible if assessments[key]["pass"]]
    if passed:
        return "original" if "original" in passed else passed[0]
    return min(
        eligible,
        key=lambda k: (
            -assessments[k]["weakest_gate_count"],
            assessments[k]["worst_price_ratio"],
            k != "original",
        ),
    )
