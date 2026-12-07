"""Per-field evidence, preserving paired support, physical units and actual addresses."""

import csv
import numpy as np

from .align import FIELDS, NO_CENTER
from .assets import PROTOCOL


def mean(values):
    return float(np.mean(values, dtype=np.float64)) if len(values) else None


def field_stats(data, f, rows):
    y = data["observed_fields"][:, :, f]
    valid = rows & np.isfinite(y)

    def at(key):
        return data[key][:, :, f][valid]

    hit = at("hit")
    out = {
        "rows": int(valid.sum()),
        "retrieval_hit": mean(hit),
        "uniform": mean(at("chance")),
        "window_mode": mean(at("mode_hit")),
        "wrong_state_hit": mean(at("wrong_state_hit")),
    }
    if f >= 4 or not len(hit):
        return out
    truth = y[valid]
    reader_error = abs(at("reader_fields_bp") - truth)
    close = reader_error <= 1.0
    out.update(
        reader_mae_bp=mean(reader_error),
        reader_given_same_menu_hit=mean(at("reader_menu_hit")),
        retrieval_top_mean_mae_bp=mean(abs(at("retrieved_top_mean") - truth)),
        hit_and_reader_within_1bp=float(hit[close].sum(dtype=np.float64)),
        hit_and_reader_outside_1bp=float(hit[~close].sum(dtype=np.float64)),
        miss_and_reader_within_1bp=float((1 - hit[close]).sum(dtype=np.float64)),
        miss_and_reader_outside_1bp=float((1 - hit[~close]).sum(dtype=np.float64)),
    )
    inside = at("grid_in_range") == 1
    out["grid_support"] = int(inside.sum())
    out["grid_mae_bp"] = mean(abs(at("grid_bp") - truth)[inside])
    out["grid_wrong_state_mae_bp"] = mean(
        abs(at("wrong_state_grid_bp") - truth)[inside]
    )
    out["grid_oracle_mae_bp"] = mean(at("grid_oracle_error_bp")[inside])
    out["reader_mae_bp_on_grid_support"] = mean(reader_error[inside])
    return out


def turn_stats(data, rows):
    truth = data["truth_turn"]
    eligible = rows & (truth != NO_CENTER)
    result = {}
    for name in (
        "retrieval_turn",
        "grid_turn",
        "reader_turn",
        "wrong_retrieval_turn",
        "wrong_grid_turn",
        "wrong_reader_turn",
    ):
        pred = data[name]
        values = {}
        for label, sign in (("peak", 1), ("valley", -1)):
            a = eligible & (truth == sign)
            b = eligible & (pred == sign)
            good = int((a & b).sum())
            values[label] = {
                "actual": int(a.sum()),
                "called": int(b.sum()),
                "correct": good,
                "precision": good / int(b.sum()) if b.any() else None,
                "recall": good / int(a.sum()) if a.any() else None,
            }
        values["calls_on_nonturn"] = int((eligible & (truth == 0) & (pred != 0)).sum())
        result[name] = values
    overlaps = {}
    for label, sign in (("peak", 1), ("valley", -1)):
        centers = eligible & (truth == sign)
        retrieval = data["retrieval_turn"] == sign
        reader = data["reader_turn"] == sign
        overlaps[label] = {
            "both": int((centers & retrieval & reader).sum()),
            "retrieval_only": int((centers & retrieval & ~reader).sum()),
            "reader_only": int((centers & ~retrieval & reader).sum()),
            "neither": int((centers & ~retrieval & ~reader).sum()),
        }
    result["same_center_overlap"] = overlaps
    return result


def summarize(data):
    shape = data["hit"].shape[:2]
    paired = np.broadcast_to(
        data["whole_block"][:, None] & data["matched"][:, None], shape
    )
    ages = np.arange(511, -1, -1)
    out = {
        "all_windows": shape[0],
        "paired_windows": int(paired[:, 0].sum()),
        "blocks": int(len(np.unique(data["market_block"][paired[:, 0]]))),
        "age_bands": {},
        "market_blocks": {},
    }
    plain = 10000 * np.abs(data["state"] / data["true"] - 1)
    reanchored = 10000 * np.abs(data["diagnostic_reanchored_ohlc"] / data["true"] - 1)
    for lo, hi in [(0, 511), *PROTOCOL["age_bands"]]:
        rows = paired & (ages >= lo) & (ages <= hi)
        values = {}
        for f, name in enumerate(FIELDS):
            values[name] = {
                "all": field_stats(data, f, rows),
                "unique_value": field_stats(
                    data, f, rows & (data["equivalent_count"][:, :, f] == 1)
                ),
            }
            if f in (1, 2):
                v = data["observed_fields"][:, :, f]
                values[name]["long_wick"] = field_stats(data, f, rows & (v >= 3))
                values[name]["zero_wick"] = field_stats(data, f, rows & (v == 0))
        out["age_bands"][f"{lo}-{hi}"] = {
            "fields": values,
            "turns": turn_stats(data, rows),
            "one_anchor_ohlc_mae_bp": mean(plain[rows]),
            "diagnostic_prior_close_reanchored_ohlc_mae_bp": mean(reanchored[rows]),
        }
    for block in np.unique(data["market_block"][paired[:, 0]]):
        rows = paired & (data["market_block"][:, None] == block)
        out["market_blocks"][str(block)] = {
            k: field_stats(data, f, rows) for f, k in enumerate(FIELDS)
        }
    return out


def example_table(path, data, index, seed, period):
    date = (data["time"][index].astype("datetime64[m]")).astype(str)
    fields = (
        "observed_fields",
        "retrieved_top_mean",
        "best_rank",
        "equivalent_count",
        "top_count",
        "hit",
        "chance",
        "mode_hit",
        "wrong_state_hit",
        "reader_fields_bp",
        "reader_menu_hit",
        "grid_bp",
        "grid_top_count",
        "wrong_state_grid_bp",
        "grid_oracle_error_bp",
        "grid_in_range",
    )
    candle_names = [
        prefix + p
        for prefix in ("true_", "reader_", "diagnostic_reanchored_")
        for p in ("open", "high", "low", "close")
    ]
    cols = [
        "seed",
        "period_min",
        "product",
        "contract",
        "window_index",
        "run",
        "offset",
        "bar_1based",
        "lag",
        "time_shanghai",
        "field",
        "unit",
        *fields,
        *candle_names,
        "prior_drift_log_bp",
        "local_close_error_log_bp",
        "close_error_log_bp",
        "true_turn",
        "retrieval_turn",
        "reader_turn",
        "grid_turn",
        "retrieval_p_peak",
        "retrieval_p_valley",
    ]

    def number(value):
        return format(float(value), ".10g") if np.isfinite(value) else ""

    def label(value):
        return {1: "peak", -1: "valley", 0: "other", NO_CENTER: ""}[int(value)]

    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(cols)
        for j in range(512):
            candles = [
                number(x)
                for key in ("true", "state", "diagnostic_reanchored_ohlc")
                for x in data[key][index, j]
            ]
            drift = [
                number(data[k][index, j])
                for k in (
                    "prior_drift_log_bp",
                    "local_close_error_log_bp",
                    "close_error_log_bp",
                )
            ]
            turns = [
                label(data[k][index, j])
                for k in ("truth_turn", "retrieval_turn", "reader_turn", "grid_turn")
            ]
            probs = [
                number(x) for x in data["retrieval_turn_probability"][index, j, 1:]
            ]
            for f, field in enumerate(FIELDS):
                vals = [
                    number(data[k][index, j, f]) if f < data[k].shape[-1] else ""
                    for k in fields
                ]
                writer.writerow(
                    [
                        seed,
                        period,
                        data["product"][index],
                        data["contract"][index],
                        index,
                        *data["addresses"][index],
                        j + 1,
                        511 - j,
                        date[j],
                        field,
                        "bp" if f < 4 else "contracts",
                        *vals,
                        *candles,
                        *drift,
                        *turns,
                        *probs,
                    ]
                )
