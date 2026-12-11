"""Reproduce fixed addresses and scales with only observed bars. Never runs a network."""

import argparse
import json
from pathlib import Path
import numpy as np

from .common import DESIGN, ROOT, save_json
from .data import Market, exposure_digest
from .evaluate import matched_windows, paired_coordinates
from .prices import targets
from .probe import fixed_pairs
from .scales import local_scales


def calibration(market):
    scale_rows = []
    supports = {}
    for per in DESIGN["periods"]:
        if ("train", per, 513) not in market.tables:
            continue
        panel = market.panel("train", per, DESIGN["scale_train_windows_per_period"])
        fields = np.stack([targets(market.get(a, 512)["value"][:, :4]) for a in panel])
        supports[str(per)] = len(fields)
        scale_rows.append(fields)
    rows = np.concatenate(scale_rows)
    columns = [rows[..., k] for k in range(4)] + [np.diff(rows[..., 0], axis=1)]
    scales = [
        max(
            DESIGN["scale_floor_bp"],
            float(np.quantile(abs(v), DESIGN["scale_quantile"])),
        )
        for v in columns
    ]
    return {
        "catalog": market.receipt,
        "train_windows": supports,
        "fields": ["close_level", "body", "upper", "lower", "close_move"],
        "scales_log_bp": scales,
    }


def prescore(cache, dest):
    market = Market(cache)
    approved = json.loads((ROOT / "configs/qualified.json").read_text())
    if market.receipt != approved["catalog_sha256"]:
        raise ValueError("Wrong market")
    chain = "00" * 32
    exposure = {}
    for step in range(1, DESIGN["updates"] + 1):
        chain = exposure_digest(chain, market.training(step))
        if step % DESIGN["checkpoint_every"] == 0:
            exposure[str(step)] = chain
    save_json(dest / "exposure.json", exposure)
    save_json(
        dest / "probe.json", {"catalog": market.receipt, "pairs": fixed_pairs(market)}
    )
    save_json(dest / "scales.json", calibration(market))
    save_json(dest / "local-scales.json", local_scales(market))
    panels = {"catalog": market.receipt}
    for split in ("development", "final"):
        panels[split] = {}
        for p in DESIGN["periods"]:
            rows = market.panel(split, p, DESIGN["panel_per_period"])
            if not rows:
                continue
            match = matched_windows(market, rows)
            blocks, inside = paired_coordinates(market, rows, match)
            panels[split][str(p)] = {
                "addresses": rows,
                "donors": match,
                "blocks": blocks.tolist(),
                "inside": inside.tolist(),
            }
    save_json(dest / "panels.json", panels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    if (ROOT / "release.json").is_file() and args.destination.resolve() == (
        ROOT / "configs"
    ).resolve():
        raise ValueError(
            "Reproduce the frozen configuration in a separate output directory"
        )
    prescore(args.cache, args.destination)
