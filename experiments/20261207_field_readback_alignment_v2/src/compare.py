"""Replay the archived prices before attributing any difference to a reading interface."""

import numpy as np
import torch

from .align import (
    NO_CENTER,
    path_diagnostics,
    physical_fields,
    price_fields,
    price_turns,
    read_fields,
)
from .assets import PROTOCOL
from .common import EVALUATION
from .features import features
from .reader import quotes


def tensors(raw, period, device):
    return {
        k: torch.as_tensor(v, device=device)
        for k, v in features(raw, [period] * len(raw)).items()
    }


def encode(model, rows, per, device):
    pieces = []
    for i in range(0, len(rows), 8):
        raw = np.stack(rows[i : i + 8])
        with torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            pieces.append(model.encoder(tensors(raw, per, device)["x"]).float())
    return torch.cat(pieces)


def draw(reader, z, anchors, per_batch):
    # Match the parent: its frozen reader runs in FP32, and cumulative prices in FP64 on CPU.
    prices = []
    for i in range(0, len(z), per_batch):
        local = reader(z[i : i + per_batch]).cpu()
        prices.append(
            quotes(local, torch.from_numpy(anchors[i : i + per_batch])).numpy()
        )
    return np.concatenate(prices)


def verify_draw(prices, archive):
    if (
        not np.isfinite(prices).all()
        or not np.isfinite(archive).all()
        or (archive <= 0).any()
    ):
        raise ValueError("Nonfinite or nonpositive reconstructed panel")
    np.testing.assert_allclose(
        prices,
        archive,
        rtol=PROTOCOL["ohlc_replay_rtol"],
        atol=PROTOCOL["ohlc_replay_atol"],
        err_msg="Archived readout did not replay",
    )
    return float((10000 * np.abs(prices / archive - 1)).max())


def grid_turns(bp):
    eps = EVALUATION["turn_deadband_log_bp"] * 1e-4
    s = (bp > 10000 * np.expm1(eps)).astype("i1") - (
        bp < 10000 * np.expm1(-eps)
    ).astype("i1")
    tags = np.full(bp.shape, NO_CENTER, dtype="i1")
    tags[:, 1:-1] = np.where(s[:, 1:-1] * s[:, 2:] < 0, s[:, 1:-1], 0)
    return tags


@torch.inference_mode()
def compare_panel(model, reader, panel, raw, donors, period, device):
    z = encode(model, raw, period, device)
    anchors = panel["true"][:, 0, 0].copy()
    replay = {
        "own_max_error_bp": verify_draw(draw(reader, z, anchors, 16), panel["state"])
    }
    matched = np.flatnonzero(panel["matched"])
    wrong = torch.zeros_like(z)
    if len(matched):
        wz = encode(model, [donors[i] for i in matched], period, device)
        wrong[torch.as_tensor(matched, device=device)] = wz
        replay["donor_max_error_bp"] = verify_draw(
            draw(reader, wz, anchors[matched], 8), panel["shuffle"][matched]
        )
    blind = price_fields(panel["state"])
    result = {k: v for k, v in panel.items() if k != "shuffle"}
    result["reader_fields_bp"] = blind
    result.update(path_diagnostics(panel["true"], panel["state"]))
    result["truth_turn"] = price_turns(panel["true"])
    result["reader_turn"] = price_turns(panel["state"])
    result["wrong_reader_turn"] = price_turns(panel["shuffle"])
    result["wrong_reader_turn"][~panel["matched"]] = NO_CENTER
    parts = []
    for i in range(0, len(raw), 8):
        sl = slice(i, i + 8)
        b = tensors(raw[sl], period, device)
        actual = physical_fields(raw["value"][sl], b["valid"].cpu().numpy())
        out = read_fields(
            model, z[sl], wrong[sl], b, actual, blind[sl], PROTOCOL["grid_bp_segments"]
        )
        for key in ("wrong_state_hit", "wrong_state_grid_bp"):
            out[key][~panel["matched"][sl]] = np.nan
        out["wrong_retrieval_turn"][~panel["matched"][sl]] = NO_CENTER
        out["observed_fields"] = actual
        parts.append(out)
    result.update({k: np.concatenate([part[k] for part in parts]) for k in parts[0]})
    result["grid_turn"] = grid_turns(result["grid_bp"][:, :, 3])
    result["wrong_grid_turn"] = grid_turns(result["wrong_state_grid_bp"][:, :, 3])
    result["wrong_grid_turn"][~panel["matched"]] = NO_CENTER
    return result, replay
