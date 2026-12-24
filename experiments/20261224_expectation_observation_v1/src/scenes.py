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


def scene(g, signs, shift=False):
    # A window is four closed excursions, all have the same endpoints.
    b = len(signs)

    def draw(low, high):
        return torch.randint(low, high, (b, 4, 1), generator=g)

    i = torch.arange(128)[None, None, :]
    width = draw(18, 33) if not shift else draw(12, 22)
    center = draw(52, 77) if not shift else draw(34, 95)
    j = i - center
    support = (j >= -width) & (j < width)
    sign = torch.where(j < 0, 1.0, -1.0)
    shape = sign * (1 - (2 * (j + 0.5) / width).abs().sub(1).abs()) if shift else sign
    shape = shape * support
    amplitude = draw(3, 8)
    draw_noise = torch.randint(-1, 2, (b, 4, 128), generator=g)
    noise = draw_noise * (i > 0) * (i < 127)
    # Nuisance wicks have the same values in all matched counterfactuals.
    wick = torch.randint(0, 3, (b, 2, 512), generator=g)
    if signs.ndim == 3:
        shape = shape[:, None]
        amplitude = amplitude[:, None]
        noise = noise[:, None]
        wick = wick[:, None].expand(-1, signs.size(1), -1, -1)
    close = (signs[..., None] * shape * amplitude + noise).reshape(-1, 512)
    op = torch.nn.functional.pad(close[:, :-1], (1, 0))
    up, down = wick.reshape(-1, 2, 512).unbind(1)
    return torch.stack(
        [op, torch.maximum(op, close) + up, torch.minimum(op, close) - down, close], 2
    ).float()


def sample(g, b, aligned=True):
    s = 2 * torch.randint(2, (b, 4), generator=g) - 1
    if aligned:
        surprise = torch.randint(8, (b,), generator=g) == 0
        s[:, 3] = s[:, :3].prod(1) * (1 - 2 * surprise.long())
    return scene(g, s), torch.stack([s[:, 0] * s[:, 2], s[:, 1] * s[:, 3]], 1).float()


def panel(g, b, shift=False):
    # Exchange both independent directions of the second view, keeping the first exact.
    p = 2 * torch.randint(2, (b, 2), generator=g) - 1
    s = torch.empty(b, 4, 4, dtype=torch.long)
    s[:, :, [0, 2]] = p[:, None, :].expand(-1, 4, -1)
    s[:, :, [1, 3]] = torch.tensor([[-1, -1], [-1, 1], [1, -1], [1, 1]])[
        None, :, :
    ].expand(b, -1, -1)
    x = scene(g, s, shift)
    y = torch.stack([s[:, :, 0] * s[:, :, 2], s[:, :, 1] * s[:, :, 3]], 2)
    return x, y.reshape(-1, 2).float()
