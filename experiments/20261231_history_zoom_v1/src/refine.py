"""Deterministic OHLC recombination in one shared price coordinate system."""

import torch


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def legal(p):
    o, h, low, c = p.unbind(-1)
    return (
        torch.isfinite(p).all(-1)
        & (h >= torch.maximum(o, c))
        & (low <= torch.minimum(o, c))
    )


def merge(left, right):
    return torch.stack(
        (
            left[..., 0],
            torch.maximum(left[..., 1], right[..., 1]),
            torch.minimum(left[..., 2], right[..., 2]),
            right[..., 3],
        ),
        -1,
    )
