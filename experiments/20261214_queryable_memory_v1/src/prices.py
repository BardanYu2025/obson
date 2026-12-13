"""A single native-period window, continuous log-bp targets, and conversion to quotes."""

import numpy as np
import torch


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
        [*(np.arcsinh(1000 * v) for v in shape), valid, idle], axis=-1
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


def quotes(fields, anchor):
    level, body, upper, lower = fields.double().unbind(-1)
    op = level - body
    logs = torch.stack(
        (op, torch.maximum(op, level) + upper, torch.minimum(op, level) - lower, level),
        dim=-1,
    )
    return anchor.double().reshape(-1, 1, 1) * torch.exp(logs / 1e4)
