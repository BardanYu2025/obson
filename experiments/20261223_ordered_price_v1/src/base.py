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
