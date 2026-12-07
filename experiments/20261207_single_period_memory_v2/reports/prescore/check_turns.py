"""Reproduce the scorer checks using disjoint training-period windows and no model."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from src.common import DESIGN, EVALUATION, ROOT, sha
from src.data import AGES, Market
from src.evaluate import matched_windows, paired_coordinates
from src.score import NAMES, metrics, score


def independent_turns(observed, drawn, threshold):
    def legs(prices):
        close = prices[:, 3]
        steps = np.diff(close)
        if threshold:
            steps = np.log1p(steps / close[:-1]) * 10000
        return np.where(steps > threshold, 1, np.where(steps < -threshold, -1, 0))

    a, b = legs(observed), legs(drawn)

    def classes(s):
        turns = np.where(s[:-1] * s[1:] < 0, s[:-1], 0)
        return turns, s[:-1] * s[1:] == 0

    truth, flat = classes(a)
    pred, _ = classes(b)
    center_lag = np.arange(510, 0, -1)
    checked = []
    for lo, hi in AGES:
        keep = (center_lag >= lo) & (center_lag <= hi)
        t, p, f = truth[keep], pred[keep], flat[keep]
        checked.append(
            {
                "peak": (t == 1).sum(),
                "valley": (t == -1).sum(),
                "hit_peak": ((p == 1) & (t == 1)).sum(),
                "hit_valley": ((p == -1) & (t == -1)).sum(),
                "called_peak": (p == 1).sum(),
                "called_valley": (p == -1).sum(),
                "flat": f.sum(),
                "false_flat": (f & (p != 0)).sum(),
                "trend": ((t == 0) & ~f).sum(),
                "false_trend": ((t == 0) & ~f & (p != 0)).sum(),
            }
        )
    return checked


def main(cache):
    market = Market(cache)
    approved = json.loads((ROOT / "configs/qualified.json").read_text())
    assert market.receipt == approved["catalog_sha256"]
    threshold = EVALUATION["turn_deadband_log_bp"]
    report = {
        "catalog_sha256": market.receipt,
        "bars_sha256": sha(cache / "bars.bin"),
        "split": "train",
        "turn_deadband_log_bp": threshold,
        "jitter": "Independent uniform [-0.05,0.05] log bp per bar, scale all four prices, anchor exact.",
        "shift": "Replace rows [100,300) with rows [99,299); zero-based.",
        "windows": {},
        "model_or_heldout_scores_used": False,
    }
    for period in (1, 5, 15):
        addresses = market.panel("train", period, 64)
        assert len(addresses) == 64
        rng = np.random.default_rng([512, period])
        facts = Counter()
        accumulated = {}
        for address in addresses:
            assert market.runs[address[0]][3] == "train"
            raw = market.get(address, 512)["value"][:, :4]
            op, high, low, close = raw.T
            move = np.diff(close)
            bp = np.abs(np.log1p(move / close[:-1])) * 10000
            facts.update(
                bars=len(raw),
                legs=len(move),
                nonzero_legs=int((move != 0).sum()),
                small_nonzero_legs=int(((move != 0) & (bp <= threshold)).sum()),
                same_open_prior_close=int((op[1:] == close[:-1]).sum()),
                zero_upper=int((high == np.maximum(op, close)).sum()),
            )
            noise = rng.uniform(-0.05, 0.05, 512)
            noise[0] = 0
            shifted = raw.copy()
            shifted[100:300] = raw[99:299]
            for name, pred in (
                ("exact", raw),
                ("jitter", raw * np.exp(noise * 1e-4)[:, None]),
                ("shift_one", shifted),
                ("flat", np.full_like(raw, op[0])),
            ):
                rows = score(raw, pred)
                for prefix, band in (("", threshold), ("strict_", 0.0)):
                    for index, counts in enumerate(independent_turns(raw, pred, band)):
                        for field, count in counts.items():
                            assert rows[index, NAMES.index(prefix + field)] == count
                if name not in accumulated:
                    accumulated[name] = np.zeros(rows.shape[-1])
                accumulated[name] += rows.sum(0)
        result = {}
        for name, totals in accumulated.items():
            m = metrics(totals)
            for which in (m, m["strict_quote_order"]):
                assert (
                    which["flat"] + which["trend"] + which["peak"] + which["valley"]
                    == 64 * 510
                )
            fields = (
                "peak",
                "valley",
                "hit_peak",
                "hit_valley",
                "called_peak",
                "called_valley",
                "peak_precision",
                "valley_precision",
                "peak_recall",
                "valley_recall",
                "flat",
                "false_flat",
                "flat_false_rate",
                "trend",
                "false_trend",
                "trend_false_rate",
            )
            result[name] = {
                "four_hit_rate": m["four_hit_rate"],
                "price_mae_bp": m["price_mae_bp"],
                "primary": {f: m[f] for f in fields},
                "strict": {f: m["strict_quote_order"][f] for f in fields},
            }
        report["windows"][period] = {
            "addresses": addresses,
            "observed": dict(facts),
            "checks": result,
        }
    return report


def panel_support(cache):
    market = Market(cache)
    if (
        market.receipt
        != json.loads((ROOT / "configs/qualified.json").read_text())["catalog_sha256"]
    ):
        raise ValueError("Unexpected source catalog")
    report = {
        "catalog_sha256": market.receipt,
        "turn_deadband_log_bp": EVALUATION["turn_deadband_log_bp"],
        "scope": "Observed market labels only on predeclared paired supports; no predictions.",
    }
    for split in ("development", "final"):
        report[split] = {}
        for period in (1, 5, 15, 60):
            panel = market.panel(split, period, DESIGN["panel_per_period"])
            result = {
                "windows": len(panel),
                "paired_windows": 0,
                "blocks": 0,
                "by_age": {},
            }
            report[split][period] = result
            if not panel:
                continue
            blocks, inside = paired_coordinates(
                market, panel, matched_windows(market, panel)
            )
            result["paired_windows"] = int(inside.sum())
            result["blocks"] = len(np.unique(blocks[inside]))
            totals = np.zeros((len(AGES), len(NAMES)))
            for addr, eligible in zip(panel, inside):
                if eligible:
                    raw = market.get(addr, 512)["value"][:, :4]
                    totals += score(raw, raw)
            for band, values in zip(AGES, totals):
                m = metrics(values)
                if m:
                    fields = ("peak", "valley", "flat", "trend")
                    result["by_age"]["%d-%d" % band] = {
                        k: {f: v[f] for f in fields}
                        for k, v in (
                            ("primary", m),
                            ("strict", m["strict_quote_order"]),
                        )
                    }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("--panel-support", action="store_true")
    args = parser.parse_args()
    result = panel_support(args.cache) if args.panel_support else main(args.cache)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
