"""Fully observed interval geometry. Positions are native bars, never wall time."""

import torch
from torch.nn import functional as F

SCALES = (16, 64, 256, 512)
LEVELS = (512, 256, 128, 64, 32, 16)
_SUFFIX = (31, 14, 2, 0)
STORE = [j for j in range(32) if j not in _SUFFIX] + list(_SUFFIX)
RESTORE = [STORE.index(i) for i in range(32)]


def segments(x, n):
    if n not in LEVELS or x.shape[1:] != (512, 4):
        raise ValueError("Expected 512 complete OHLC bars")
    if n == 16:
        return x[:, -16:]
    return x.reshape(-1, n, 4)


def normalized(x):
    # x contains log prices in bp. Calculate each interval independently.
    low = x[:, :, 2].amin(1)
    width = x[:, :, 1].amax(1) - low
    p = (x - low[:, None, None]) / width.clamp_min(1e-8)[:, None, None]
    gap = F.pad(p[:, 1:, 0] - p[:, :-1, 3], (1, 0))
    v = torch.ones_like(gap)
    v[:, 0] = 0
    return torch.cat([p, gap[:, :, None], v[:, :, None]], -1), width


def aggregate(x):
    return torch.stack(
        [x[..., 0, 0], x[..., 1].amax(-1), x[..., 2].amin(-1), x[..., -1, 3]], -1
    )


def shape_facts(seg):
    """Eight equal bins; retain within-bin structure and the order of changes."""
    z, r = normalized(seg)
    p = z[:, :, :4].unflatten(1, (8, -1))
    o, h, low, c = p.unbind(-1)
    up = h - torch.maximum(o, c)
    down = torch.minimum(o, c) - low
    body = c - o
    # Use the shared parent coordinate frame. No threshold event labels.
    m = p.size(2) // 2
    a, b = aggregate(p[:, :, :m]), aggregate(p[:, :, m:])
    d = details(a, b)
    g = z[:, :, 4].unflatten(1, (8, -1))
    extra = torch.stack(
        [up.amax(2), down.amax(2), body.abs().mean(2), g.abs().amax(2)], -1
    )
    # Additional order and duration targets, independent of the test rule.
    returns = z[:, 1:, 3] - z[:, :-1, 3]
    total = returns.abs().sum(1)
    u = returns.relu() / total.clamp_min(1e-8)[:, None]
    v = (-returns).relu() / total.clamp_min(1e-8)[:, None]
    k = (u.cumsum(1) * v - v.cumsum(1) * u).sum(1)
    above = z[:, :, 3] > 0.5
    ids = torch.arange(1, above.size(1) + 1, device=z.device)

    def dwell(region):
        last_out = (ids * ~region).cummax(1).values
        return (ids - last_out).amax(1).float() / len(ids)

    shape = torch.stack(
        [
            z[:, :, 3].mean(1),
            z[:, :, 3].std(1, unbiased=False),
            (returns[:, 1:] * returns[:, :-1] < 0).float().mean(1),
            k * 4,
            above.float().mean(1),
            dwell(above),
            dwell(z[:, :, 3] < 0.5),
            (above[:, 1:] != above[:, :-1]).float().mean(1),
        ],
        -1,
    )
    mag = torch.stack(
        [r.log1p(), (total * r).log1p(), (returns.norm(dim=1) * r).log1p()], 1
    )
    return torch.cat(
        [aggregate(p).flatten(1), d.flatten(1), extra.flatten(1), shape], 1
    ), mag


def details(a, b):
    return torch.stack(
        [
            a[..., 3] - a[..., 0],
            b[..., 0] - a[..., 3],
            a[..., 1] - b[..., 1],
            a[..., 2] - b[..., 2],
        ],
        -1,
    )


def fractions(a, b):
    # Invertible coordinates in the parent's range. First term uses low, not open.
    lo = torch.minimum(a[..., 2], b[..., 2])
    width = torch.maximum(a[..., 1], b[..., 1]) - lo
    return torch.cat(
        [(a[..., 3] - lo).unsqueeze(-1), details(a, b)[..., 1:]], -1
    ) / width.clamp_min(1e-8).unsqueeze(-1), width > 0


def root_prices(raw):
    # All levels are in log basis points relative to the external first open.
    scale = 100 * F.softplus(raw[..., 0])
    low = -scale * raw[..., 1].sigmoid()
    return torch.stack(
        [torch.zeros_like(low), low + scale, low, low + scale * raw[..., 2].sigmoid()],
        -1,
    )


def split(parent, ratios):
    """Parent closes and extremes are predicted, never teacher-forced."""
    o, h, low, c = parent.unbind(-1)
    mid, bridge, dh, dl = ratios.unbind(-1)
    w = h - low
    ca = (low + w * mid).clamp(min=low, max=h)
    ob = (ca + w * bridge).clamp(min=low, max=h)
    # Project signed extrema differences into the two legal child envelopes.
    left_high = torch.maximum(h + (dh * w).clamp_max(0), torch.maximum(o, ca))
    right_high = torch.maximum(h - (dh * w).clamp_min(0), torch.maximum(ob, c))
    left_low = torch.minimum(low + (dl * w).clamp_min(0), torch.minimum(o, ca))
    right_low = torch.minimum(low - (dl * w).clamp_max(0), torch.minimum(ob, c))
    a = torch.stack([o, left_high, left_low, ca], -1)
    b = torch.stack([ob, right_high, right_low, c], -1)
    return torch.stack([a, b], 2).flatten(1, 2)
