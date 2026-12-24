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
