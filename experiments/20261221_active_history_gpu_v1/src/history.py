"""Only the hidden price targets touch the intact window during mask training."""

from typing import NamedTuple

import torch

from .attention import timeline
from .data import clear


class Scene(NamedTuple):
    g: torch.Tensor
    f: torch.Tensor
    z: torch.Tensor
    key: torch.Tensor
    allowed: torch.Tensor
    price: torch.Tensor
    moves: torch.Tensor
    visible: torch.Tensor
    query: torch.Tensor
    decoy: torch.Tensor


def row(x):
    return torch.arange(len(x), device=x.device)


def take(x, i):
    return x[row(x).reshape(-1, *([1] * (i.ndim - 1))), i]


def targets(x, visible, side):
    """Within-hole paths start at the first hidden open. Each length divisible by four."""
    hole = ~visible
    k = hole.long().sum(1)
    start = hole.long().argmax(1)
    p = timeline(x).float()
    base = p[row(x), start, 0]
    t = torch.arange(512, device=x.device)
    segment = (t[None, :] - start[:, None]) * 4 // k[:, None]
    membership = segment[:, None, :] == torch.arange(4, device=x.device)[None, :, None]
    line = p[:, :, 1 if side > 0 else 2] - base[:, None]
    path = (line[:, None, :] * membership).sum(2) * 4 / k[:, None]
    o, h, lo, c = p.unbind(2)
    shape = torch.stack(
        [h - lo, (c - o).abs(), h - torch.maximum(o, c), torch.minimum(o, c) - lo], 2
    )
    stats = (shape * hole[:, :, None]).sum(1) / k[:, None]
    return torch.stack(
        [
            torch.asinh(path / (100 * k.float().sqrt()[:, None])),
            torch.asinh(stats / 100),
        ],
        1,
    )


@torch.no_grad()
def scene(models, x, visible, side, span=511):
    # Discard any record bits and use clean unencoded prices as input. At the first
    # visible bar AFTER the gap, subtract its gap from its return and zero the gap.
    net, zero = models
    clean = clear(x, visible)
    rec = net(clean, True, visible)
    q = net.recover(rec, True)
    assert torch.equal(q, clean)
    g = net.read(rec)
    z = zero.read(zero(q, True, visible))
    p = timeline(q).float()
    # No full-window price normalization. All features below are functions of clean data.
    partial = p[:, :, [1, 3]] * visible[:, :, None]
    counts = visible.reshape(len(x), 16, 32).sum(2, keepdim=True).clamp_min(1)
    f = (partial.reshape(len(x), 16, 32, 2).sum(2) / counts / 800).flatten(1)
    t = torch.arange(512, device=x.device)
    # All 17 in-bounds historical bars must be visible. Missing edges are padded.
    excluded = torch.nn.functional.max_pool1d(
        (~visible).float()[:, None, :], 17, stride=1, padding=8
    )[:, 0].bool()
    eligible = (~excluded) & (t < 511) & (t >= 511 - span)
    # Only one candle per key. No address or attention weight enters the answerer.
    where = torch.stack([t / 511, (511 - t) / (543 - t)], 1).expand(len(x), -1, -1)
    move = torch.asinh(q / 100)
    key = torch.cat([move, torch.asinh((p - p[:, -1:, 3:]) / 400), where], 2)
    # Query is the requested side and task, and the geometry of the hole. No target values.
    k = (~visible).float().sum(1)
    center = ((~visible) * t).sum(1) / k.clamp_min(1)
    query = torch.stack(
        [
            k / 32,
            torch.where(k > 0, center / 511, torch.ones_like(center)),
            torch.full_like(k, side),
        ],
        1,
    )
    # Diagnostic only. Reverse the visible historical increments within this
    # window, never borrow a different sample or disturb the real reader input.
    idx = torch.cat((t[:511].flip(0), t[-1:]))
    reversed_q = q[:, idx].clone()
    reversed_q[:, 0, 0] -= reversed_q[:, 0, 1]
    reversed_q[:, 0, 1] = 0
    rev_visible = visible[:, idx]
    reversed_q = clear(reversed_q, rev_visible)
    decoy = net.read(net(reversed_q, True, rev_visible))
    return Scene(g, f, z, key, eligible, p, move, visible, query, decoy)


def local(s, index):
    """Only called after the hard choice at scoring. -1 means abstention."""
    j = index.clamp_min(0)
    p = s.price
    i = j[..., None] + torch.arange(-8, 9, device=j.device)
    in_bounds = (i >= 0) & (i < 511)
    good = in_bounds & take(s.visible, i.clamp(0, 510))
    seq = take(p, i.clamp(0, 510))
    center = take(p, j)
    rel = torch.asinh((seq[..., 3] - center[..., None, 3]) / 100) * good
    # 16 closes, center returns/wicks, 4 neighborhood means, 4 terminal
    # distances, 4 signed crossing distances. Explicit null = all zeros.
    movements = take(s.moves, i.clamp(0, 510))
    n = good.sum(-1, keepdim=True).clamp_min(1)
    shape = (movements.abs() * good[..., None]).sum(-2) / n
    end = p[:, -1].reshape(len(p), *([1] * (j.ndim - 1)), 4)
    dist = torch.asinh((center - end) / 100)
    o, h, lo, c = center.unbind(-1)
    gap = torch.stack(
        [h - end[..., 1], h - end[..., 3], lo - end[..., 2], lo - end[..., 3]], -1
    )
    extra = gap / (1 + gap.abs())
    a = torch.cat(
        [rel[..., :8], rel[..., 9:], take(s.moves, j), shape, dist, extra], -1
    )
    return a * (index >= 0)[..., None]


def peak(s, side):
    price = s.price[:, :, 1 if side > 0 else 2] * side
    return price.masked_fill(~s.allowed, -torch.inf).argmax(1)


def random_pool(s, draws, seed):
    # A dedicated device generator keyed by the step, never consumed by the models.
    g = torch.Generator(device=s.g.device).manual_seed(seed)
    r = torch.rand(s.allowed.shape, generator=g, device=s.g.device, dtype=torch.float64)
    return r.masked_fill(~s.allowed, -1).argsort(dim=1, descending=True, stable=True)[
        :, :draws
    ]


def placebo(s, index, seed=None):
    # Similar time distance & candle range, exclude the entire original neighborhood.
    j = index.clamp_min(0)
    t = torch.arange(512, device=j.device)
    vol = torch.asinh((s.price[:, :, 1] - s.price[:, :, 2]) / 100)
    d = (j[:, None] - t).abs()
    score = d / 64 + (vol - take(vol, j)[:, None]).abs()
    ok = s.allowed & (d > 16)
    # For short spans use a different center when disjointness is impossible.
    fallback = s.allowed & (d > 0)
    choice = torch.where(ok.any(1, keepdim=True), ok, fallback)
    cost = score.masked_fill(~choice, torch.inf)
    if seed is None:
        picked = cost.argmin(1)
    else:
        # Uniform among up to eight nearest matches. No labels, same window only.
        g = torch.Generator(device=index.device).manual_seed(seed)
        pool = cost.argsort(dim=1, stable=True)[:, :8]
        u = torch.rand(pool.shape, generator=g, device=index.device)
        pick = u.masked_fill(~take(choice, pool), -1).argmax(1)
        picked = take(pool, pick)
    return torch.where(index < 0, -1, picked)


def swap_surroundings(original, donor):
    # Keep the chosen center and all of its end-relative distances. Replace
    # only the ordered closes around the center and the neighborhood summary.
    out = original.clone()
    out[..., :16] = donor[..., :16]
    out[..., 20:24] = donor[..., 20:24]
    return out
