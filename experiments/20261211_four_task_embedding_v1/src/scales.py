"""Training-only scales for exactly the four input price features."""

import json
import numpy as np

from .common import DESIGN, ROOT
from .prices import price_inputs, targets


def local_scales(market):
    features, gaps, addresses, by_period = [], [], {}, {}
    for p in DESIGN["periods"]:
        if ("train", p, 512) not in market.tables:
            continue
        panel = market.panel("train", p, DESIGN["scale_train_windows_per_period"])
        raw = np.stack([market.get(a, 512) for a in panel])
        price = raw["value"][..., :4]
        features.append(price_inputs(price, raw["time"], [p] * len(panel))[..., :4])
        gaps.append(1e4 * np.log(price[:, 1:, 0] / price[:, :-1, 3]))
        addresses[str(p)] = panel
        f = features[-1]
        physical = targets(price)
        columns = [physical[..., k] for k in range(4)] + [np.diff(physical[..., 0])]
        by_period[str(p)] = {
            "feature_scales": [
                max(
                    float(
                        np.quantile(
                            abs(f[:, 1:, k] if k == 3 else f[..., k]),
                            DESIGN["scale_quantile"],
                        )
                    ),
                    DESIGN["feature_scale_floor"],
                )
                for k in range(4)
            ],
            "scales_log_bp": [
                max(
                    float(np.quantile(abs(v), DESIGN["scale_quantile"])),
                    DESIGN["scale_floor_bp"],
                )
                for v in columns
            ],
        }
    f = np.concatenate(features)
    values = []
    for col in range(4):
        v = f[:, 1:, col] if col == 3 else f[..., col]
        values.append(
            max(
                float(np.quantile(abs(v), DESIGN["scale_quantile"])),
                DESIGN["feature_scale_floor"],
            )
        )
    return {
        "catalog_sha256": market.receipt,
        "split": "train",
        "addresses": addresses,
        "feature_scales": values,
        "gap_scale_log_bp": max(
            float(np.quantile(abs(np.concatenate(gaps)), DESIGN["scale_quantile"])),
            DESIGN["gap_scale_floor_bp"],
        ),
        "feature_order": ["body", "upper", "lower", "open_gap"],
        "first_gap_supervised": False,
        "by_period": by_period,
        "period_normalization_is_loss_metadata_not_model_input": True,
        "level_and_edge_scales": json.loads((ROOT / "configs/scales.json").read_text())[
            "scales_log_bp"
        ],
    }
