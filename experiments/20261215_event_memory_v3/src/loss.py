"""Losses run over the complete logical batch, including all cross-window comparisons."""

import numpy as np
import torch
from torch.nn import functional as F

from .common import DESIGN
from .events import event_terms
from .geometry import LEVELS, STORE, aggregate, fractions, segments, shape_facts
from .model import unit_shape


def windows(m, addresses, device):
    # Supply log prices only. Never send time, instrument, label or disjoint support to model.
    bars = np.stack([m.get(a, 513)["value"][:, :4] for a in addresses])
    views = np.concatenate([bars[:, :512], bars[:, 1:]])
    return torch.tensor(np.log(views) * 1.0e4, device=device), torch.tensor(
        views[:, 0, 0].copy(), device=device
    )


def facts(x):
    fields = []
    energies = []
    for n in LEVELS:
        f, v = shape_facts(segments(x, n))
        fields.append(f.reshape(len(x), -1, 104))
        energies.append(v.reshape(len(x), -1, 3))
    return torch.cat(fields, 1)[:, STORE].float(), torch.cat(energies, 1)[
        :, STORE
    ].float()


def smooth(d):
    return F.smooth_l1_loss(d, torch.zeros_like(d), reduction="none")


def structure(pred, true):
    x, m = pred
    y, v = true
    factors = x.new_tensor(
        [1.0] * 32 + [2.0] * 32 + [3.0] * 32 + [1.0, 2.0, 2.0, 2.0, 1.0, 2.0, 2.0, 2.0]
    )
    row = smooth((x - y) * factors).mean(-1) * 0.8 + smooth((m - v) / 3).mean(-1) * 0.2
    # Equal weight to the four independently served suffixes and to internal addresses.
    return 0.5 * (row[:, -4:].mean() + row[:, :-4].mean())


def rank_term(model_dist, target_dist, temperature):
    """All strict nearer/farther comparisons. No division by tiny batch variance."""
    # [scope, anchor, candidate]. Exclude self from both sides.
    n = model_dist.shape[1]
    valid = ~torch.eye(n, device=model_dist.device, dtype=torch.bool)
    delta = target_dist.unsqueeze(-2) - target_dist.unsqueeze(-1)
    mask = (valid[:, None, :] & valid[:, :, None]) & (delta > 1.0e-5)
    weight = mask * delta.clamp(max=1.0)
    margin = model_dist.unsqueeze(-1) - model_dist.unsqueeze(-2)
    cost = F.softplus(margin / temperature)
    return (weight * cost).sum((-1, -2, -3)), weight.sum((-1, -2, -3))


def geometry(z, true, sizes):
    y, energy = true
    if 2 * sum(sizes) != len(z):
        raise ValueError("Unpaired batch")

    # Both A and B are eligible separately. Overlapping A and B never compete.
    def split(v):
        a, b = v[:, -4:].chunk(2, 0)
        return torch.stack([a, b]).transpose(1, 2).split(sizes, dim=2)

    # All windows at a given index use the same native period.
    shape_losses = []
    vol_losses = []
    for v, t, k in zip(split(z), split(y), split(energy), strict=True):
        v = v.flatten(0, 1)
        t = t.flatten(0, 1)
        k = k.flatten(0, 1)

        def differences(u):
            return (u[:, :, None, :] - u[:, None, :, :]).abs().mean(-1)

        teacher = (
            0.25 * differences(t[:, :, :32])
            + 0.35 * differences(t[:, :, 32:64])
            + 0.25 * differences(t[:, :, 64:96])
            + 0.15 * differences(t[:, :, 96:])
        )
        shape = unit_shape(v)
        pred = 1 - shape @ shape.transpose(-1, -2)
        shape_losses.append(rank_term(pred, teacher, 0.12))
        strength = (v[:, :, None, 192:] - v[:, None, :, 192:]).norm(dim=-1) / 8
        vol_losses.append(rank_term(strength, differences(k), 0.3))

    def combined(entries):
        num, den = zip(*entries)
        return torch.stack(num).sum() / torch.stack(den).sum().clamp_min(1e-8)

    return 0.75 * combined(shape_losses) + 0.25 * combined(vol_losses)


def mean_mask(v, mask):
    return (v * mask).sum(-1) / mask.sum(-1).clamp_min(1)


def prices(decoded, x):
    fields, levels, ratios = decoded
    # All coordinates are log bp relative to each independent first open.
    truth = (x - x[:, :1, :1]).float()
    y = levels[-1]
    a = truth
    supervision = []
    for k in range(8, -1, -1):
        t, ok = fractions(a[:, ::2], a[:, 1::2])
        cost = smooth((ratios[k] - t) * 2).mean(-1)
        supervision.append(mean_mask(cost, ok).mean())
        a = aggregate(a.unflatten(1, (-1, 2)))
    local = torch.stack(supervision).mean()

    def candle(p):
        o, h, low, c = p.unbind(-1)
        return torch.stack(
            [
                c - o,
                h - torch.maximum(o, c),
                torch.minimum(o, c) - low,
                o - F.pad(c[:, :-1], (1, 0)),
            ],
            -1,
        )

    cy = candle(y)
    bar = smooth((cy - candle(truth)) / 4).mean()
    level = smooth((y - truth) / 40).mean()
    change = y[:, :, 3].diff(dim=1)
    target = truth[:, :, 3].diff(dim=1)
    legs = smooth((change - target) / 5)
    peak = (target[:, :-1] > 0.5) & (target[:, 1:] < -0.5)
    valley = (target[:, :-1] < -0.5) & (target[:, 1:] > 0.5)
    both = (legs[:, :-1] + legs[:, 1:]) / 2
    turns = (
        sum(mean_mask(both, mask).mean() for mask in [peak, valley, ~(peak | valley)])
        / 3
    )
    span = (
        sum(
            smooth(
                ((y[:, n:, 3] - y[:, :-n, 3]) - (truth[:, n:, 3] - truth[:, :-n, 3]))
                / (5 * n**0.5)
            ).mean()
            for n in (4, 16, 64, 256)
        )
        / 4
    )
    left, right = cy.chunk(2, 0)
    u, v = change.chunk(2, 0)
    match = 0.5 * (
        smooth((left[:, 1:, :3] - right[:, :-1, :3]) / 4).mean()
        + smooth((u[:, 1:] - v[:, :-1]) / 5).mean()
    )
    return (
        0.32 * local
        + 0.18 * bar
        + 0.15 * level
        + 0.10 * legs.mean()
        + 0.12 * turns
        + 0.08 * span
        + 0.05 * match
    )


def price_pair(decoder, z, x):
    # Take the row before the first learned projection. No local states, anchor or keys.
    return prices(decoder(z[:, -1], root_only=True), x), prices(decoder(z), x)


def losses(net, z, x, sizes, *, return_prices=False):
    truth = facts(x)
    pair = price_pair(net.decoder, z, x)
    a, b = DESIGN["single_row"]["price_weights_single_full"]
    result = torch.stack(
        [
            structure(net.direct(z), truth),
            geometry(z, truth, sizes)
            if net.encoder.arm == "rank"
            else event_terms(net.events, z, x, sizes).mean(),
            a * pair[0] + b * pair[1],
        ]
    )
    return (result, pair) if return_prices else result
