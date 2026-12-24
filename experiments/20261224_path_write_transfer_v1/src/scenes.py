import torch


def stream(seed):
    return torch.Generator().manual_seed(seed)


def walk(g, b, n):
    # Continuous log quotes. Nonzero opens and variable background, all known as of bar n.
    amp = 2.0 ** torch.randint(-1, 2, (b, 1, 1), generator=g)
    gaps = torch.randn(b, n, generator=g) * (torch.rand(b, n, generator=g) < 0.1)
    gaps[:, 0] = 0
    body = torch.randn(b, n, generator=g)
    c = (gaps + body).cumsum(1)
    o = c - body
    up, dn = torch.rand(2, b, n, generator=g)
    return (
        torch.stack([o, torch.maximum(o, c) + up, torch.minimum(o, c) - dn, c], 2) * amp
    )


def mirror(x):
    return -x[..., [0, 2, 1, 3]]


def candles(gen, b, n):
    # One grid per window, with gaps, true contacts, one-step and wider wicks.
    def rng(*dims, k):
        return torch.randint(k, dims, generator=gen)

    tick = torch.tensor([0.5, 1.0, 2.0])[rng(b, 1, k=3)]
    gap = (rng(b, n, k=3) - 1) * (rng(b, n, k=12) == 0)
    gap[:, 0] = 0
    body = rng(b, n, k=5) - 2
    c = (gap + body).cumsum(1)
    o = c - body
    up, dn = torch.tensor([0, 0, 0, 1, 1, 2, 3])[rng(2, b, n, k=7)]
    return torch.stack(
        [o, torch.maximum(o, c) + up, torch.minimum(o, c) - dn, c], 2
    ) * tick[:, :, None], tick


def loose(g, b, n):
    # Independent closing and opening displacements, with a common random background.
    bg = 2 * torch.randn(b, 1, generator=g)
    o, c = torch.randn(2, b, n, generator=g) + bg
    o[:, 0] = 0
    u, d = torch.rand(2, b, n, generator=g)
    return torch.stack([o, torch.maximum(o, c) + u, torch.minimum(o, c) - d, c], 2)


def quartet(g, b, n=512):
    # Equal multiset. Extreme roles swap; one inner and one outer candle swap.
    # All background bars have zero body. Guards keep the total gap invariant.
    out = []
    for _ in range(b):

        def pick(a, c):
            return int(torch.randint(a, c, (1,), generator=g))

        i, j = pick(16, n // 3), pick(2 * n // 3, n - 14)
        k = pick(i + 3, j - 2)
        l = pick(3, i - 2) if pick(0, 2) else pick(j + 3, n - 2)
        level = float(pick(-4, 5))
        o = torch.randint(-3, 4, (n,), generator=g).float() / 4 + level
        o[0] = 0
        w = torch.randint(1, 5, (2, n), generator=g).float() / 4
        x = torch.stack([o, o + w[0], o - w[1], o], 1)
        for idx in (i, j, k, l):
            x[idx - 1 : idx + 2] = level
        high = torch.tensor([0.0, 5.0, -0.5, 0.0]) + level
        low = torch.tensor([0.0, 0.5, -5.0, 0.0]) + level
        amp = float(pick(2, 6)) / 2
        rising = torch.tensor([0.0, amp + 0.25, -0.25, amp]) + level
        falling = torch.tensor([0.0, 0.25, -amp - 0.25, -amp]) + level
        for a, c in ((high, low), (low, high)):
            for left, right in ((rising, falling), (falling, rising)):
                v = x.clone()
                v[i], v[j], v[k], v[l] = a, c, left, right
                out.append(v)
    return torch.stack(out)
