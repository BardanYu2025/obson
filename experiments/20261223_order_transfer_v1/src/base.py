"""One prefix state. Only artificial data in this study."""

import torch


def rot(x, a):
    u, v = x.chunk(2, -1)
    s, c = a.sin().to(x.dtype), a.cos().to(x.dtype)
    return torch.cat((u * c - v * s, u * s + v * c), -1)


def factors(ohlc, unit):
    # Price conversion in double precision before the first network projection.
    p = ohlc.double()
    anchor = p[:, 0, 0]
    q = (torch.log(p) - torch.log(anchor)[:, None, None]) * (10000 / unit)
    return q.float(), anchor


def mass(n):
    i = torch.arange(n)
    row = i[:, None]
    age = row - i
    common = 1 / (row + 1) + 1 / (n - i)
    return (age >= 0) * (common + 1 / (n - age)) / (3 * n)


def cost(e, radius):
    x = e.abs()
    local = x / (1 + x)
    if radius is None or radius == 1:
        return local
    middle = 0.5 + (x - 1) * 0.25
    # Tail is C1 at radius and its supremum is (1+radius)/2.
    tail = 0.25 * (1 + radius) + 0.25 * (1 + radius) * ((x - radius) / (1 + x))
    return torch.where(x <= 1, local, torch.where(x <= radius, middle, tail))


def candle(e, radius):
    mean = e.mean(-1)
    shape = torch.linalg.vector_norm(e - mean[..., None], dim=-1) * 0.5
    return cost(mean, radius) + cost(shape, None)
