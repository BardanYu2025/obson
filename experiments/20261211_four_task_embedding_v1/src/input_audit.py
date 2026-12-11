"""Data arithmetic only. Invert the public price inputs and measure the fixed compressor before learning."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .baseline import dct_fields
from .common import ROOT, save_json
from .data import Market
from .prices import inputs, quotes, targets
from .score import metrics, score


def audit(market):
    panels = json.loads((ROOT / "configs/panels.json").read_text())
    if market.receipt != panels["catalog"]:
        raise ValueError("Wrong frozen market")
    report = {}
    for key, cell in panels["development"].items():
        rows = np.stack(
            [
                market.get(addr, 512)
                for addr, keep in zip(cell["addresses"], cell["inside"])
                if keep
            ]
        )
        actual = rows["value"][..., :4]
        body, upper, lower, gap = np.moveaxis(
            np.sinh(inputs(rows, [int(key)] * len(rows))[..., :4].astype("f8")) / 1000,
            -1,
            0,
        )
        initial = actual[:, 0, 0]
        close = initial[:, None] * np.cumprod((1 + gap) * (1 + body), axis=1)
        op = close / (1 + body)
        oracle = np.stack(
            (
                op,
                np.maximum(op, close) + op * upper,
                np.minimum(op, close) - op * lower,
                close,
            ),
            axis=-1,
        )
        _, approx = dct_fields(targets(actual))
        decoded = quotes(torch.from_numpy(approx), torch.from_numpy(initial)).numpy()
        totals = metrics(
            np.stack([score(x, y) for x, y in zip(actual, decoded)]).sum((0, 1))
        )
        report[key] = {
            "paired_windows": len(rows),
            "native_bars": int(np.prod(op.shape)),
            "largest_input_inverse_error_bp": float(
                (abs(oracle - actual) / actual).max() * 1e4
            ),
            "dct_768": {
                k: totals[k]
                for k in (
                    "price_mae_bp",
                    "four_hit_rate",
                    "peak",
                    "valley",
                    "hit_peak",
                    "hit_valley",
                    "peak_recall",
                    "valley_recall",
                )
            },
        }
    return {"catalog": market.receipt, "learned_checkpoints": 0, "development": report}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    save_json(args.report, audit(Market(args.cache)))
