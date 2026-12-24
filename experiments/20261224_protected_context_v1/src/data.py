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


def material(seed, b, n, kind):
    """Same latent signs across the length and amplitude panels. No regime label enters a model."""
    assert n in (128, 512) and kind in ("unit", "vary", "switch", "null")
    g = stream(seed)
    rho = torch.tensor([-0.75, -0.25, 0.25, 0.75])[torch.randint(4, (b,), generator=g)]
    loc = torch.randint(96, 417, (b,), generator=g)
    if kind == "switch":
        assert n == 512
        rho = rho.sign() * 0.75
    if kind == "null":
        rho *= 0
    r = rho[:, None].expand(-1, 511)
    if kind == "switch":
        # Incoming transition into bar loc (zero based) is the first of the new type.
        r = torch.where(torch.arange(1, 512)[None, :] < loc[:, None], r, -r)
    first = torch.randint(2, (b, 1), generator=g) * 2 - 1
    follow = (torch.rand(b, 511, generator=g) < (1 + r) / 2) * 2 - 1
    sign = torch.cat([first, follow], 1).cumprod(1)
    amp = torch.randint(1, 4, (b, 512), generator=g)
    wicks = torch.randint(0, 3, (2, b, 512), generator=g)
    move = (sign if kind == "unit" else sign * amp).float()
    c = move.cumsum(1)
    o = c - move
    h = torch.maximum(o, c) + wicks[0]
    low = torch.minimum(o, c) - wicks[1]
    return torch.stack([o, h, low, c], 2)[:, :n].contiguous(), rho, loc


def fraction(x):
    o, h, low, c = x.unbind(-1)
    width = h - low
    return (c - o) / torch.where(width > 0, width, 1.0)
