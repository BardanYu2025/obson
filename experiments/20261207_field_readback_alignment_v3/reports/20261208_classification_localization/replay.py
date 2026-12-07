"""CPU arithmetic for the existing 1-minute paired development panel; no networks or weights."""

import hashlib
import importlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

root = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(root))
parent = "experiments.20261207_single_period_memory_v3.src"
diagnostic = "experiments.20261207_field_readback_alignment_v3.src"
data = importlib.import_module(parent + ".data")
panels = importlib.import_module(parent + ".evaluate")
align = importlib.import_module(diagnostic + ".align")
grid_turns = importlib.import_module(diagnostic + ".compare").grid_turns
protocol = importlib.import_module(diagnostic + ".assets").PROTOCOL
design = importlib.import_module(parent + ".common").DESIGN
cache = root / "experiments/20261207_single_period_memory_v1/runs/local_qualification"
prior = json.loads(
    (
        Path(__file__).resolve().parent.parent
        / "20261208_development_85639cd8/audit.json"
    ).read_text()
)
assert (
    prior["identity"]["release"]
    == hashlib.sha256(
        (
            root / "experiments/20261207_field_readback_alignment_v3/release.json"
        ).read_bytes()
    ).hexdigest()
)
assert (
    prior["identity"]["parent"]["release"]
    == hashlib.sha256(
        (
            root / "experiments/20261207_single_period_memory_v3/release.json"
        ).read_bytes()
    ).hexdigest()
)
market = data.Market(cache)
panel = market.panel("development", 1, 256)
matches = panels.matched_windows(market, panel)
blocks, inside = panels.paired_coordinates(market, panel, matches)
for values, field in (
    (panel, "addresses"),
    ([a or (-1, -1) for a in matches], "matches"),
    (blocks, "blocks"),
    (inside, "whole_block"),
):
    assert (
        hashlib.sha256(np.asarray(values, dtype="<i8").tobytes()).hexdigest()
        == protocol["panels"]["1"][field + "_sha256"]
    )
assert market.receipt == protocol["catalog_sha256"]
raw = np.stack([market.get(a, 512) for a, valid in zip(panel, inside) if valid])
f = data.features(raw, np.ones(len(raw), dtype=int))
ohlc = raw["value"][..., :4]
body, upper, lower, gap = np.moveaxis(
    np.sinh(f["x"][..., :4].astype("f8")) / 1000, -1, 0
)
close = ohlc[:, :1, 0] * np.cumprod((1 + body) * (1 + gap), axis=1)
op = np.column_stack((ohlc[:, 0, 0], close[:, :-1] * (1 + gap[:, 1:])))
prices = np.stack(
    (op, np.maximum(op, close) + op * upper, np.minimum(op, close) - op * lower, close),
    axis=-1,
)
truth = align.price_turns(ohlc)
inverted = align.price_turns(prices)
per_bar_bp = (np.abs(prices / ohlc - 1) * 10000).max(axis=-1)
modes = ("fp32", "bf16_rounded", "bf16_rolled")
predictions = {name: [] for name in modes}
grid = align.grid_for(3, protocol["grid_bp_segments"])
grid_tensor = torch.as_tensor(grid)
grid_keys = align.scalar_key(
    torch.from_numpy(np.arcsinh(0.1 * grid).astype("f4")), design["query_width"]
)
grid_pred = {"fp32": [], "bf16_rounded": []}
query_value = np.arcsinh(1000 * (gap + body + gap * body)).astype("f4")
torch.set_num_threads(1)
assert f["valid"][:, 1:, 3].all()
for i in range(0, len(raw), 4):
    section = slice(i, i + 4)
    keys = align.scalar_key(
        torch.from_numpy(f["keys"][section, 1:, 3]), design["query_width"]
    )
    query = F.normalize(
        align.scalar_key(
            torch.from_numpy(query_value[section, 1:]), design["query_width"]
        ),
        dim=-1,
    )
    values = torch.from_numpy(align.price_fields(ohlc[section])[:, 1:, 3].copy())
    for mode in modes:
        q = query if mode != "bf16_rolled" else torch.roll(query, 255, dims=1)
        if mode == "fp32":
            sim = torch.bmm(q, keys.transpose(1, 2))
        else:
            # Match BF16 operand/output formats; FP32 CPU accumulation, not CUDA execution.
            q = q.bfloat16().float()
            k = keys.bfloat16().float()
            sim = torch.bmm(q, k.transpose(1, 2)).bfloat16().float()
        p = align.sign_probabilities(sim / design["temperature"], values).numpy()
        legs = np.full((len(p), 512, 3), np.nan, dtype="f4")
        legs[:, 1:, :] = p
        predicted = align.probability_calls(align.turn_probabilities(legs))
        predictions[mode].append(predicted)
        if mode in grid_pred:
            gk = grid_keys if mode == "fp32" else grid_keys.bfloat16().float()
            gsim = q @ gk.T
            if mode == "bf16_rounded":
                gsim = gsim.bfloat16().float()
            gsim /= design["temperature"]
            best = gsim == gsim.amax(dim=-1, keepdim=True)
            idx = (
                grid_tensor.abs()
                .expand_as(gsim)
                .masked_fill(~best, torch.inf)
                .argmin(dim=-1)
            )
            grid_pred[mode].append(grid_tensor[idx].numpy())


def counts(pred):
    return {
        label: {
            "actual": int((truth == sgn).sum()),
            "called": int((pred == sgn).sum()),
            "correct": int(((pred == sgn) & (truth == sgn)).sum()),
        }
        for label, sgn in (("peak", 1), ("valley", -1))
    }


result = {
    "period_minutes": 1,
    "paired_windows": len(raw),
    "blocks": len(np.unique(blocks[inside])),
    "bars": int(per_bar_bp.size),
    "panel_sha256": protocol["panels"]["1"],
    "temperature": design["temperature"],
    "field_query_width": design["query_width"],
    "source_archive_sha256": prior["archive_sha256"],
    "direct_input_inversion": {
        "max_ohlc_error_bp": float(per_bar_bp.max()),
        "p99_bar_max_error_bp": float(np.quantile(per_bar_bp, 0.99)),
        "correct_within_0_01bp_all_four": int((per_bar_bp < 0.01).sum()),
        "turns": counts(inverted),
    },
    "query_from_uncompressed_input": "For each legal return calculate (gap + body + gap * body) from this same bar's input. Apply the standard scalar key and normalize. This bypasses all learned parameters.",
    "within_window_menu_turns_from_input_or_wrong_position": {
        name: counts(np.concatenate(v)) for name, v in predictions.items()
    },
    "fixed_grid_from_input": {},
}
truth_return_bp = align.price_fields(ohlc)[:, 1:, 3]
for mode, batches in grid_pred.items():
    bp = np.concatenate(batches)
    turns = grid_turns(np.column_stack((np.full(len(bp), np.nan), bp)))
    result["fixed_grid_from_input"][mode] = {
        "support": int(bp.size),
        "outside_grid": int(
            ((truth_return_bp < grid[0]) | (truth_return_bp > grid[-1])).sum()
        ),
        "return_mae_bp": float(np.abs(bp - truth_return_bp).mean()),
        "turns": counts(turns),
    }
result["learned_readouts_from_prior_receipt"] = {}
for seed, source in prior["periods"]["1"]["seeds"].items():
    turn_reads = source["turn_reads_all_ages"]
    result["learned_readouts_from_prior_receipt"][seed] = {}
    for name in ("grid_turn", "wrong_grid_turn", "retrieval_turn", "reader_turn"):
        cell = turn_reads[name]
        assert all(
            cell[c]["actual"] == int((truth == tag).sum())
            for c, tag in (("peak", 1), ("valley", -1))
        )
        result["learned_readouts_from_prior_receipt"][seed][name] = {
            key: sum(cell[c][key] for c in ("peak", "valley"))
            for key in ("actual", "called", "correct")
        }
print(json.dumps(result, ensure_ascii=False, indent=2))
