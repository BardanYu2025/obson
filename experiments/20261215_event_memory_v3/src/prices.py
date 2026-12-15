"""A single native-period window, continuous log-bp targets, and conversion to quotes."""

import numpy as np
import torch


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
