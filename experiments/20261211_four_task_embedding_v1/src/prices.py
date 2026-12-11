"""A single native-period window, continuous log-bp targets, and conversion to quotes."""

import numpy as np
import torch
from torch.nn import functional as F

from .common import EVALUATION


def inputs(bars, periods):
    return price_inputs(bars["value"][..., :4], bars["time"], periods)


def price_inputs(ohlc, time, periods):
    o, h, low, c = np.moveaxis(np.asarray(ohlc, dtype=np.float64), -1, 0)
    prev = np.concatenate((c[:, :1], c[:, :-1]), axis=1)
    gap = (o - prev) / prev
    gap[:, 0] = 0.0
    valid = np.ones_like(o)
    valid[:, 0] = 0.0
    idle = np.zeros_like(o)
    idle[:, 1:] = (
        np.log1p(np.maximum(0, np.diff(time, axis=1) - np.asarray(periods)[:, None]))
        / 8
    )
    shape = [(c - o) / o, (h - np.maximum(o, c)) / o, (np.minimum(o, c) - low) / o, gap]
    return np.stack(
        [*(np.arcsinh(1000 * v) for v in shape), valid, idle, np.zeros_like(o)], axis=-1
    ).astype("f4")


def targets(ohlc):
    """Last axis is close level, signed body, upper length, lower length, in log basis points."""
    o, h, low, c = np.moveaxis(np.asarray(ohlc, dtype=np.float64), -1, 0)
    return (
        np.stack(
            (
                np.log(c / o[..., :1]),
                np.log(c / o),
                np.log(h / np.maximum(o, c)),
                np.log(np.minimum(o, c) / low),
            ),
            axis=-1,
        )
        * 1e4
    )


def turning_edges(close):
    """One boolean per signed edge, including both legs of each true interior extremum."""
    bp = EVALUATION["turn_deadband_log_bp"] / 10000
    prev, curr = close[:, :-1], close[:, 1:]
    up, down = curr > prev * np.exp(bp), curr < prev * np.exp(-bp)
    centers = (up[:, :-1] & down[:, 1:]) | (down[:, :-1] & up[:, 1:])
    mask = np.zeros_like(up)
    mask[:, :-1] |= centers
    mask[:, 1:] |= centers
    return mask


def batch(market, addresses, paired, device):
    length = 513 if paired else 512
    raw = np.stack([market.get(a, length) for a in addresses])
    periods = [market.runs[i][2] for i, _ in addresses]
    if paired:
        raw = np.concatenate((raw[:, :-1], raw[:, 1:]), axis=0)
        periods = periods * 2
    price = raw["value"][..., :4]
    return {
        "x": torch.as_tensor(inputs(raw, periods), device=device),
        "target": torch.as_tensor(targets(price).astype("f4"), device=device),
        "turn_edges": torch.as_tensor(turning_edges(price[..., 3]), device=device),
        # Loss normalization only. Never passed to the encoder or decoder.
        "period_index": torch.tensor(
            [(1, 5, 15).index(p) for p in periods], device=device
        ),
    }


def physical_fields(raw, scales, arm="local", gap_scale=1.0):
    raw = raw.float()
    body = raw[..., 1] * scales[1]
    if arm == "local":
        gap = torch.cat(
            (torch.zeros_like(body[:, :1]), raw[:, 1:, 0] * gap_scale), dim=1
        )
        # All local changes are decoded once; cumsum is a deterministic differentiable scan.
        level = torch.cumsum(body + gap, dim=1, dtype=torch.float32)
    elif arm == "direct":
        level = torch.cat((body[:, :1], raw[:, 1:, 0] * scales[0]), dim=1)
    else:
        raise ValueError("Unknown output parameterization")
    wicks = F.softplus(raw[..., 2:]) * scales[2:4]
    return torch.cat((level.unsqueeze(-1), body.unsqueeze(-1), wicks), dim=-1)


def local_features(fields):
    """Exactly the encoder's four asinh percentage features, from one decoded price path."""
    level, body, upper, lower = fields.unbind(-1)
    gap = torch.cat(
        (torch.zeros_like(level[:, :1]), torch.diff(level, dim=1) - body[:, 1:]), dim=1
    )
    b, u, d, g = (x / 10000 for x in (body, upper, lower, gap))
    # H/O = max(1,C/O) exp(u), L/O = min(1,C/O) exp(-d).
    fractions = torch.stack(
        (
            torch.expm1(b),
            torch.exp(b.clamp_min(0)) * torch.expm1(u),
            torch.exp(b.clamp_max(0)) * -torch.expm1(-d),
            torch.expm1(g),
        ),
        dim=-1,
    )
    return torch.asinh(1000 * fractions)


def quotes(fields, anchor):
    level, body, upper, lower = fields.double().unbind(-1)
    op = level - body
    logs = torch.stack(
        (op, torch.maximum(op, level) + upper, torch.minimum(op, level) - lower, level),
        dim=-1,
    )
    return anchor.double().reshape(-1, 1, 1) * torch.exp(logs / 1e4)
