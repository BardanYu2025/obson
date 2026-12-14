"""Independent synthetic OHLC paths in log units. No file or market loader."""

import numpy as np
import torch


def candles(c):
    o = np.concatenate([c[:, :1], c[:, :-1]], axis=1)
    return np.stack((o, np.maximum(o, c), np.minimum(o, c), c), axis=-1)


def normalize(x):
    lo = x[:, :, 2].amin(1)
    span = (x[:, :, 1].amax(1) - lo).clamp_min(1e-6)
    p = (x - lo[:, None, None]) / span[:, None, None]
    g = torch.zeros_like(p[:, :, 0])
    g[:, 1:] = p[:, 1:, 0] - p[:, :-1, 3]
    valid = torch.ones_like(g)
    valid[:, 0] = 0
    return torch.cat((p, g[..., None], valid[..., None]), dim=-1), lo, span


def targets(close):
    # Eight independent 64-bar questions. Exclude the seven edges BETWEEN blocks.
    d = close.double().reshape(-1, 8, 64).diff(dim=2)
    rms = d.square().mean((1, 2), keepdim=True).sqrt()
    if (rms < 1e-12).any():
        raise ValueError("degenerate parent")
    return d / rms


def sample(stream, n):
    rng = np.random.default_rng(stream)
    close = rng.normal(size=(n, 512)).cumsum(1)
    raw = candles(close)
    raw[:, :, 1] += rng.exponential(0.25, close.shape)
    raw[:, :, 2] -= rng.exponential(0.25, close.shape)
    x = torch.from_numpy(raw)
    return normalize(x)[0].float().contiguous(), targets(x[:, :, 3])
