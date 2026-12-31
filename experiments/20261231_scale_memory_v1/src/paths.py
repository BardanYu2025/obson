"""A generated integer price tape. No external samples, dates or labels."""

import torch
from model import N, relative
from refine import merge, details, legal, require


def tape(number, seed):
    # Four families interleaved. Slopes and wicks are in arbitrary quote units.
    g = torch.Generator().manual_seed(seed)

    def normal(*size):
        return torch.randn(*size, generator=g, dtype=torch.float64)

    i = torch.arange(number)
    shape = normal(number, N)
    family = (i % 4)[:, None]
    drift = normal(number, 1).sign()
    repeat = normal(number, 8).repeat(1, 4)
    # Walk, trending, piecewise return to the starting price, distant repetition.
    bridge = shape.reshape(number, 4, 8)
    bridge = (bridge - bridge.mean(-1, keepdim=True)).flatten(1)
    shape = torch.where(family == 1, shape + 0.42 * drift, shape)
    shape = torch.where(family == 2, bridge, shape)
    shape = torch.where(family == 3, repeat + 0.4 * shape, shape)
    amp = (normal(number, 1).clamp(-2, 2) * 0.38).exp()
    step = (shape * amp * 4).round()
    if number:
        w = step[2::4].reshape(-1, 4, 8)
        w[:, :, -1] = -w[:, :, :-1].sum(-1)
    # Gaps are a separate source of variation. At even indexes reserved
    # for a synthetic edit the opening always agrees with the last close.
    gaps = (normal(number, N) * 2.5).round()
    gaps[:, ::2] = 0
    gaps *= torch.rand(number, N, generator=g) < 0.08
    c = 10000 + (step + gaps).cumsum(-1)
    o = c - step
    h = torch.maximum(o, c) + 1 + (normal(number, N).abs() * 1.8 * amp).round()
    low = torch.minimum(o, c) - 1 - (normal(number, N).abs() * 1.8 * amp).round()
    q = torch.stack((o, h, low, c), -1)
    require(legal(q).all() and (q > 0).all(), "generated prices")
    return q


def pair(q, seed):
    # The first split reveals junctions 2 mod 4, the last split 1 or 3 mod 4.
    # Gap at odd junctions may disqualify edits. Do not alter the original.
    g = torch.Generator().manual_seed(seed)
    n = len(q)
    a = torch.arange(n)
    late = (a // 4) % 2 == 1
    legal_edge = q[:, :-1, 3] == q[:, 1:, 0]
    edge = torch.arange(1, N)
    eligible = legal_edge & torch.where(late[:, None], edge % 2 == 1, edge % 4 == 2)
    require(eligible.any(-1).all(), "no legal intervention")
    t = torch.rand(n, N - 1, generator=g).masked_fill(~eligible, -1).argmax(-1) + 1
    v = q.clone()
    shift = (torch.randint(0, 2, (n,), generator=g) * 2 - 1).double()
    v[a, t - 1, 3] += shift
    v[a, t, 0] += shift
    require(legal(v).all(), "one tick could not be moved")
    return v, t


def raw(q):
    return relative(q, torch.full((len(q),), N))[0]


def targets(x):
    branch = []
    while x.size(1) > 8:
        a, b = x[:, ::2], x[:, 1::2]
        branch.append(details(a, b))
        x = merge(a, b)
    return [x, *reversed(branch)]


def batch(count, seed):
    q = tape(count, seed)
    v, t = pair(q, seed + 60000)
    x = raw(torch.cat((q, v)))
    return x, targets(x), t
