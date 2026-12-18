"""Log candles without calendar, real data or model imports."""

import torch


def candles(c, w, g):
    o = torch.cat([torch.zeros_like(c[..., :1]), c[..., :-1]], -1)
    up, low = w * torch.rand((2, *c.shape), generator=g)
    return torch.stack([o, torch.maximum(o, c) + up, torch.minimum(o, c) - low, c], -1)


def batch(n, b, g, walk_only=False):
    assert n % 8 == 0 and b % 2 == 0
    p, k = b // 2, n // 4

    def u(*x):
        return torch.rand(*x, generator=g)

    if walk_only or float(u(1)) < 0.5:
        dr = torch.randn(b, n + 1, generator=g) * (0.2 + 0.6 * u(b, 1))
        x = candles(dr.cumsum(-1), 0.5, g)
    else:
        walk = (torch.randn(p, 4, k, generator=g) * (0.25 + u(p, 4, 1))).cumsum(-1)
        c = walk - walk[..., -1:] * (torch.arange(1, k + 1) / k)
        a = candles(c, 0.5, g)
        table = torch.tensor(
            [
                [1, 0, 2, 3],
                [0, 2, 1, 3],
                [0, 1, 3, 2],
                [3, 1, 2, 0],
                [2, 1, 0, 3],
                [0, 3, 2, 1],
            ]
        )
        perm = table[torch.randint(len(table), (p,), generator=g)]
        other = a[torch.arange(p)[:, None], perm]
        bridge = torch.cat([a, other]).reshape(b, n, 4)
        x = torch.cat([torch.zeros_like(bridge[:, :1]), bridge], 1)
    mask = (u(1, n // 2, 1) > 0.5) == torch.tensor([True, False])
    return x, mask.reshape(1, n).expand(b, n)


def order(n, b, g):
    # novel smooth lobes. Last quarter is exactly equal within every swap.
    k = n // 4
    t = torch.arange(k)[None, :] / (k - 1)

    def u(*s):
        return torch.rand(*s, generator=g)

    side = (u(b, 1) > 0.5).float() * 2 - 1

    def sample():
        hump = (4 * t * (1 - t)).pow(1 + 2 * u(b, 1)) * (1 + 0.6 * (t - 0.5))
        a = (2 + 5 * u(b, 1)) * hump
        d = (2 + 5 * u(b, 1)) * hump.flip(1)
        zero = torch.zeros_like(a)
        c = torch.stack([side * a, zero, -side * d, zero], 1)
        c[:, 3, 1:] = (0.15 * torch.randn(b, k - 1, generator=g)).cumsum(1)
        x = candles(c, 0.12, g)
        return torch.cat([x, x[:, [2, 1, 0, 3]]]).reshape(2 * b, n, 4)

    return sample(), sample()


def binding(n, b, g):
    # 2x2 factorial: swap a remote wick between two shelves, and vary
    # which shelf the present visits. No suffix-only or past-only solution.
    def u(*s):
        return torch.rand(*s, generator=g)

    spread = 3 + 4 * u(b, 1)
    c = (u(b, n) - 0.5) * 0.8
    k = n // 8
    a, bx = slice(k, 2 * k), slice(4 * k, 5 * k)
    sign = torch.where(u(b, 1) > 0.5, 1.0, -1.0)
    c[:, a] += spread * sign
    c[:, bx] -= spread * sign
    x = candles(c, 0.35, g)
    height = 0.9 + 1.2 * u(b, 1)
    out = []
    for ref in [1, -1]:
        y = x.clone()
        y[:, -k:] += ref * spread[:, :, None] * sign[:, :, None]
        for sl in [a, bx]:
            z = y.clone()
            z[:, sl, 1] += height
            out.append(z)
    return torch.stack(out, 1).flatten(0, 1)
