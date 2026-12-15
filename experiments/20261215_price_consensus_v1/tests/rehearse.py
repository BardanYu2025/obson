"""Arithmetic only. Old review arrays, no inference or fitting."""

from pathlib import Path
import argparse
import json
import numpy as np
import torch
from src.identity import CFG
from src.assets import Cache, schedule, development
from src.reader import rebuild
from src.score import evaluate


def calculate(cache, review):
    m = Cache(cache)
    addr = schedule(m)
    values, counts = np.unique(
        np.array([m.runs[q][2] for q in addr[:, :, 0].flatten()]), return_counts=True
    )
    report = dict(
        address_digest=CFG["exposure"],
        shape=list(addr.shape),
        period_count=dict(zip(values.tolist(), counts.tolist())),
        panels={},
        oracle={},
    )
    for per in CFG["periods"]:
        paired = None
        for seed in CFG["seeds"]:
            d = development(m, review / f"event-{seed}", per)
            if paired is None:
                paired = d
            for k in ("truth", "address", "time", "contract", "blocks"):
                np.testing.assert_array_equal(paired[k], d[k])
            for key in ("free", "locked", "price", "repinned"):
                d[key] = d["old"]
            result = evaluate(d)
            assert abs(result["vs"]["old"]["all"]["gain"]) < 1e-12
            metrics = result["metrics"]
            report["panels"][f"{seed}/{per}"] = dict(
                windows=result["windows"],
                blocks=result["market_blocks"],
                parent=metrics["old"],
                controls={
                    k: metrics[k]["primary"]["mae"] for k in ("flat", "dct", "shuffle")
                },
            )
            if per != 1:
                continue
            x = d["truth"]
            y = torch.from_numpy(np.log(x / x[:, :1, :1]) * 1e4)
            old = torch.from_numpy(np.log(d["old"] / x[:, :1, :1]) * 1e4)
            delta = y[:, 31::32, 3] - old[:, 31::32, 3]
            limited = delta.clone()
            limited[:, [7, 15]] = 0
            two = delta - limited

            def describe(z):
                e = z[:, :, 3] - y[:, :, 3]
                return dict(
                    mean_log_bp=abs(z - y).mean().item(),
                    block_share=e.reshape(len(e), 16, 32)
                    .mean(-1)
                    .square()
                    .mean()
                    .item()
                    / e.square().mean().item(),
                )

            report["oracle"][str(seed)] = {
                "unchanged": describe(old),
                **{
                    k: describe(rebuild(old, v, torch.zeros_like(y[:, :, 3])))
                    for k, v in [
                        ("all_16_exact", delta),
                        ("other_14_exact", limited),
                        ("only_2_exact", two),
                    ]
                },
            }
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("review", type=Path)
    args = p.parse_args()
    print(json.dumps(calculate(args.cache, args.review), indent=2, allow_nan=False))
