"""Protected price path, aligned difference and mask losses of the original A arm."""

import torch
from torch.nn import functional as F
from .attention import timeline
from .data import clear
from .identity import CFG


def cost(p, y):
    return F.smooth_l1_loss(p, y, beta=0.2)


def opposite(values):
    return values.reshape(len(values) // 2, 2, -1).flip(1).flatten(0, 1)


def change_target(x):
    # For a common incoming return v, compare two background displacements.
    # The product is the cross term of squared normalized displacement / 2.
    idx = [-1 - k for k in CFG["context_horizons"]]
    history = -timeline(x)[:, idx, 0].float()
    scale = x.new_tensor(CFG["context_horizons"]).sqrt() * 150
    u = history / (scale + history.abs())
    v = x[:, -1, :1] / (150 + x[:, -1, :1].abs())
    return (u - opposite(u)) * v


def same_new_bar(r, zero, cross):
    # flip the swapped view back: same update on the other history
    return (r - zero) - opposite(cross - zero)


def loss(net, batch):
    spatial = True
    x, prefix, valid, seen = batch
    n = len(x)
    neutral = x.clone()
    neutral[:, -1] = 0
    blank = clear(x, seen)
    alt = x.clone()
    alt[:, -1] = x[torch.arange(n, device=x.device) ^ 1, -1]
    padded = prefix.clone()
    padded[:, -1] = 0
    full = torch.ones_like(valid)
    valid6 = torch.cat([full, full, full, seen, valid, valid])
    z = net(torch.cat((x, neutral, alt, blank, prefix, padded)), spatial, valid6)
    r, zero, cross, masked, pre, empty = net.read(z).chunk(6)
    p = timeline(x).float()
    target = torch.asinh(p / 800).reshape(n, 16, 32, 4).mean(2).flatten(1)
    y = net.path(r)
    path = 0.8 * cost(y, target) + 0.2 * cost(
        y.reshape(n, 16, 4).diff(dim=1), target.reshape(n, 16, 4).diff(dim=1)
    )
    # The terminal row is excluded from read(). For aligned prefixes the old gap cancels.
    reconstruction = cost(
        net.delta(torch.cat((r - zero, pre - empty))),
        torch.asinh(x[:, -1] / 150).repeat(2, 1),
    )
    change = cost(net.change(same_new_bar(r, zero, cross)), change_target(x))
    a, b = CFG["delta_mix"]
    delta = a * reconstruction + b * change
    # Hidden interval target only. Contiguous, strictly interior, displacement starts at its own open.
    hole = ~seen
    length = hole.sum(1).float()
    local = x[:, :, 0] * hole
    first = hole.long().argmax(1)
    local[torch.arange(n, device=x.device), first] -= x[
        torch.arange(n, device=x.device), first, 1
    ]
    b = torch.stack(
        (
            local.sum(1) / length.sqrt(),
            local.abs().sum(1) / length,
            (x[:, :, 2] * hole).sum(1) / length,
            (x[:, :, 3] * hole).sum(1) / length,
        ),
        1,
    )
    mask = cost(net.blank(masked), torch.asinh(b / 100))
    return torch.stack((path, delta, mask))
