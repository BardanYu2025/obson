"""Artificial integer OHLC only. No path or argument to read market data."""

import torch
from .data import pack_grid


def encode(p):
    return torch.from_numpy(pack_grid(p.numpy())).float()


def candles(n, g):
    r = torch.randint(-6, 7, (n, 512), generator=g)
    drift = torch.randint(-2, 3, (n, 16), generator=g).repeat_interleave(32, 1)
    unit = torch.randint(1, 17, (n, 1), generator=g)
    c = (r + drift).cumsum(1) * unit
    o = c.roll(1, 1)
    o[:, 0] = 0
    o = o + torch.randint(-1, 2, (n, 512), generator=g) * unit
    h = o.maximum(c) + torch.randint(0, 7, (n, 512), generator=g) * unit
    l = o.minimum(c) - torch.randint(0, 7, (n, 512), generator=g) * unit
    return torch.stack((o, h, l, c), 2)


def reflect(p):
    return -p[:, :, [0, 2, 1, 3]]


def twins(n, g, span, lower, unchanged=False):
    # A unique old wick, clipped at its body. Repeated high: same cut, no label change.
    p = candles(n, g)
    pos = (
        torch.randint(479, 511, (n,), generator=g)
        if span == 32
        else torch.randint(0, 479, (n,), generator=g)
    )
    row = torch.arange(n)
    h = p[:, 511 - span : 511, 1]
    h[row, pos - (511 - span)] = p[row, pos, 0].maximum(p[row, pos, 3])
    top = h.max(1).values
    size = torch.randint(1, 32, (n,), generator=g)
    top1 = top + size
    p[row, pos, 1] = top1
    alt = 511 - span + (pos - (511 - span) + span // 2) % span
    if unchanged:
        p[row, alt, 1] = top1
    # Balanced 2->1, 2->0, 1->0. Ties included.
    case = torch.arange(n) % 3
    hi = top1 + torch.where(case == 2, size, 0)
    close = torch.where(case == 0, top, top1)
    strict = (row % 2 == 1) & (size >= 2)
    mid = top + size // 2
    hi = torch.where(strict & (case != 2), mid, hi)
    close = torch.where(strict, torch.where(case == 0, top - 1, mid), close)
    p[:, -1, 0] = top - size
    p[:, -1, 1] = hi
    p[:, -1, 2] = top - size
    p[:, -1, 3] = close
    other = p.clone()
    other[row, pos, 1] = p[row, pos, 0].maximum(p[row, pos, 3])
    if lower:
        p, other = reflect(p), reflect(other)
    x = torch.stack([p, other], 1).flatten(0, 1)
    z = reflect(x) if lower else x
    prior = z[:, 511 - span : 511, 1].amax(1)
    lab = (prior >= z[:, -1, 1]).long() + (prior >= z[:, -1, 3]).long()
    assert ((lab[::2] == lab[1::2]) == unchanged).all()
    return x, lab.numpy(), pos


def snippets(n, g, lower):
    # Reverse the four same bars, not their individual OHLC. Fixed high, low,
    # time, histogram, recent 32 and four-bin means. Intervene far inside history.
    p = candles(n, g)
    row = torch.arange(n)
    addr = torch.randint(12, 460, (n,), generator=g)
    lvl = p[row, addr, 3]
    scale = torch.randint(10, 48, (n, 1), generator=g)
    idx = addr[:, None] + torch.arange(1, 5)
    c = lvl[:, None] + scale * torch.tensor([2, 1, -1, -2])
    p[row[:, None], idx] = torch.stack([c, c + scale, c - scale, c], -1)
    p[row, addr, 1] = p[:, :511, 1].amax(1) + 20
    p[:, 0, 2] = p[:, :511, 2].amin(1) - 20
    q = p.clone()
    q[row[:, None], idx] = p[row[:, None], idx].flip(1)
    if lower:
        p, q = reflect(p), reflect(q)
    return (
        torch.stack([p, q], 1).flatten(0, 1),
        torch.arange(2 * n).remainder(2).numpy(),
        addr,
    )
