"""Only synthetic paths. Paired supports contain disjoint observations."""

import torch
from torch.nn import functional as F

N, P = 512, 8


def signs(b, g):
    # eight regimes, four of each sign. Exclude equal half-turns.
    s = 2.0 * (torch.rand(b, 8, generator=g).argsort(1) < 4) - 1.0
    same = (s[:, :4] == s[:, 4:]).all(1)
    s[same] = s.new_tensor([1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0, -1.0])
    return s


def expand(s, g, shift=16):
    offset = torch.randint(-shift, shift + 1, (len(s), 1), generator=g)
    i = (torch.arange(N + 8)[None, :] + offset) % N
    return torch.gather(s, 1, i // 64)


def create(trend, power, g):
    shape = trend.shape

    def noise():
        return torch.randn(*shape, generator=g)

    vol = 1.0 + 0.45 * power
    body = vol * noise() + 0.28 * trend
    gap = 0.14 * noise()
    # source-like exact plateaus in otherwise active paths
    flat = torch.rand(shape, generator=g) < 0.12
    gap[flat] = 0
    body[flat] = 0
    # Wick size and return volatility are only weakly related.
    up = 0.43 * noise().abs() * (1 + 0.18 * power)
    down = 0.43 * noise().abs() * (1 + 0.18 * power)
    return torch.stack([body + gap, -body, up, down], -1)


def tape(b, seed):
    g = torch.Generator().manual_seed(seed)
    return create(expand(signs(b, g), g, 32), expand(signs(b, g), g, 32), g)


def clean(x):
    x = x.clone()
    x[:, 0, 0] = -x[:, 0, 1]
    return x


def select(b, step):
    g = torch.Generator().manual_seed(step)
    keep = torch.randint(0, 2, (1, N // 16), generator=g).bool()
    # Same support for all batch members, so mask addresses cannot identify positives.
    return (
        torch.stack([keep, ~keep], -1)
        .reshape(1, -1)
        .repeat_interleave(P, 1)
        .expand(b, -1)
    )


def challenge(b, seed, kind):
    # The two candidates have the same bar multiset and endpoint return,
    # except for the unavoidable start anchor. A 256-bar roll changes order.
    g = torch.Generator().manual_seed(seed)
    s = signs(b, g)

    def draw():
        u = expand(s, g)
        zero = torch.zeros_like(u)
        return create(u, zero, g) if kind == "trend" else create(zero, u, g)

    x, y = draw()[:, :N], draw()[:, :N]
    # No gap at either possible candidate start. Exact same multiset.
    y[:, ::256, 0] = -y[:, ::256, 1]
    return clean(x), clean(y), clean(y.roll(256, 1))


def transfer(b):
    # Smooth random envelope. No grid of eight regimes, fresh innovations.
    g = torch.Generator().manual_seed(719725)
    base = torch.randn(b, 1, N + 8 + 32, generator=g)
    envelope = (F.avg_pool1d(base, 33, 1)[:, 0] * 5.7).tanh()

    def draw():
        x = create(torch.zeros_like(envelope), envelope, g)[:, :N]
        x[:, ::256, 0] = -x[:, ::256, 1]
        return x

    a, b = draw(), draw()
    return a, b, b.roll(256, 1)
