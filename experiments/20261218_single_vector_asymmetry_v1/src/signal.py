"""Only synthetic paths. Paired supports contain disjoint observations."""

import torch
from torch.nn import functional as F
from .body import N, P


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


def contrast(x, y):
    a, b = F.normalize(x), F.normalize(y)
    logits = (a @ b.T) / 0.1
    target = torch.arange(len(x))
    return (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) * 0.5


def path(r):
    return r.cumsum(1)


def losses(net, t, mask, guard):
    x, old = clean(t[:, 1:513]), clean(t[:, :512])
    m = torch.ones_like(mask)
    z, sim = net.form(torch.cat([x, old, x, x]), torch.cat([m, m, mask, ~mask]), guard)
    now, prev, fst, snd = z.chunk(4)
    y = net.read(now)
    # Shared readout for every price. Local price, turns and full path.
    e = y - x
    local = (e**2).mean()
    turn = e[:, :, 0].diff(dim=1).square().mean()
    walk = path(e[:, :, 0])
    shape = (
        walk.square().mean() / 512
        + sum(
            e[:, :, 0].reshape(len(x), -1, s).sum(2).square().mean() / s
            for s in (8, 32, 128)
        )
    ) * 0.25
    # A nonlinear inverse cannot commute with subtraction. Only undo the outer linear map.
    change = net.edge(net.metric.mult(now - prev, True))
    delta = F.mse_loss(change, torch.cat([old[:, 0], x[:, -1]], 1))

    # Eight segments: signed motion and energy of hidden observations.
    def answer(blind):
        h = x[:, :, 0] * blind
        grouped = h.reshape(len(x), 8, 64)
        return torch.cat(
            [grouped.sum(-1) / (32**0.5), grouped.square().mean(-1) * 2], -1
        )

    blank = F.smooth_l1_loss(
        net.unseen(net.invert(torch.cat([fst, snd]))),
        torch.cat([answer(~mask), answer(mask)]),
    )
    a, b = sim.chunk(4)[2:]
    pair = contrast(a, b)
    return torch.stack([local, turn, shape, delta, blank, pair])


def transfer(b):
    # Smooth random envelope. No grid of eight regimes, fresh innovations.
    g = torch.Generator().manual_seed(61388)
    base = torch.randn(b, 1, N + 8 + 32, generator=g)
    envelope = (F.avg_pool1d(base, 33, 1)[:, 0] * 5.7).tanh()

    def draw():
        x = create(torch.zeros_like(envelope), envelope, g)[:, :N]
        x[:, ::256, 0] = -x[:, ::256, 1]
        return x

    a, b = draw(), draw()
    return a, b, b.roll(256, 1)
