import torch
from .identity import CFG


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


def batch(gen, step):
    n = CFG["schedule"][step % len(CFG["schedule"])]
    return candles(gen, CFG["tokens"] // n, n)[0]


def order_cases(seed, b):
    x, tick = candles(torch.Generator().manual_seed(seed), b, 512)
    hi = x[:, :256, 1].amax(1)
    lo = x[:, :256, 2].amin(1)
    t = tick[:, 0]
    # Use the closest grid point to the middle of the original range.
    mid = ((hi + lo) / (2 * t)).round() * t

    def bar(h, lower):
        return torch.stack([mid, h, lower, mid], 1)

    wide = bar(hi + t, lo - t)
    small = bar(mid, mid)
    up = bar(hi + 2 * t, mid)
    down = bar(mid, lo - 2 * t)
    a = x[:, None].repeat(1, 4, 1, 1)
    for j, v in enumerate(
        ((wide, down, small), (small, down, wide), (wide, up, small), (small, up, wide))
    ):
        a[:, j, [48, 120, 206]] = torch.stack(v, 1)
    return a.reshape(-1, 512, 4)


def events(gen, b, n):
    # Vary scale independently of the event address. Never supply any index to the network.
    # Log prices. Independent, exchangeable highs and lows with continuous tails.
    amplitude = torch.tensor([0.5, 1.0, 2.0])[torch.randint(3, (b, 1), generator=gen)]
    c = 2 * torch.rand(b, n, generator=gen) - 1
    ext = torch.empty(2, b, n).exponential_(1.0, generator=gen)
    o = torch.zeros_like(c)
    return torch.stack([o, 1 + ext[0], -1 - ext[1], c], 2) * amplitude[:, :, None]


def crosses(n, low=False, lag=1, seed=None):
    # Disjoint address and payload changes. All four variants have equal scaling.
    g = torch.Generator().manual_seed(
        (CFG["cross_seed"] if seed is None else seed) + n + int(low) * 1000 + lag * 5000
    )
    b = CFG["examples"]
    x = events(g, b, n)
    out = []
    for j in range(b):
        q = x[j].repeat(4, 1, 1)
        side, sign = (2, -1) if low else (1, 1)
        i = int(torch.randint(2, n // 2 - lag - 1, (1,), generator=g))
        k = int(torch.randint(n // 2 + 1, n - lag - 1, (1,), generator=g))
        bound = float((q[0, :, side] * sign).max())
        amp = float(q[0, :, 3].abs().max())
        for r in range(4):
            first, second = (4.0, 1.0) if r < 2 else (1.0, 4.0)
            q[r, i, side] = sign * (bound + amp * first)
            q[r, k, side] = sign * (bound + amp * second)
            u = amp * (1 if r % 2 == 0 else -1)
            q[r, i + lag, 3] = u
            q[r, k + lag, 3] = -u
        out.append(q)
    return torch.cat(out)


def scaled_windows():
    x, t = candles(
        torch.Generator().manual_seed(CFG["natural_seed"]), CFG["examples"], 512
    )
    x = x / t[:, :, None]
    # Compress only the final quarter around its preceding close.
    pivot = x[:, 383:384, 3:4]
    local = x.clone()
    local[:, 384:] = pivot + (local[:, 384:] - pivot) * 0.25
    return x, local
