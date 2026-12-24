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


def spec(g, b):
    # 2 independent excursion widths and heights. "move" fits them into 240 bars.
    width = torch.randint(14, 29, (b, 2), generator=g)
    height = torch.randint(3, 8, (b, 2), generator=g)
    return width, height


def background(g, b):
    return (
        torch.rand(b, 2, generator=g),
        torch.randint(-1, 2, (b, 512), generator=g),
        torch.randint(0, 3, (b, 2, 512), generator=g),
    )


def wave(signs, geometry, bg, panel="check"):
    w, h = geometry
    u, noise, wick = bg
    b = len(u)
    left = 16 if panel == "move" else 0
    extent = 240 if panel == "move" else 512
    free = extent - 2 * w.sum(1, keepdim=True) - 3
    a = (u * free).long().sort(1).values
    start = (
        left + a + torch.stack([torch.ones(b, dtype=torch.long), 2 * w[:, 0] + 2], 1)
    )
    assert (start[:, 0] + 2 * w[:, 0] < start[:, 1]).all()
    assert (start[:, 1] + 2 * w[:, 1] < left + extent).all()
    j = torch.arange(512)[None, None, :] - start[..., None]
    size = w[..., None]
    pulse = ((j >= 0) & (j < 2 * size)) * torch.where(j < size, 1.0, -1.0)
    if panel == "shape":
        pulse *= 1.0 - (2 * ((j + 0.5) / size).remainder(1.0) - 1.0).abs()
    pulse *= h[..., None]
    r = (signs[..., None] * pulse[:, None]).sum(2) + noise[:, None]
    r[:, :, 0] = r[:, :, -1] = 0
    return r.reshape(-1, 512), start


def paired(g, b):
    a = torch.randint(0, 2, (b, 3), generator=g) * 2 - 1
    mismatch = torch.where(torch.randint(8, (b,), generator=g) > 0, 1, -1)
    first = a[:, :2, None].transpose(1, 2)
    second = torch.stack([a[:, 2], a.prod(1) * mismatch], -1)[:, None]
    geom1, geom2 = spec(g, b), spec(g, b)
    bg1, bg2 = background(g, b), background(g, b)
    x = wave(first, geom1, bg1)[0]
    y = wave(second, geom2, bg2)[0]
    other = wave(second, geom1, bg2)[0]
    return x, y, other


def panel(g, b, name):
    signs = torch.tensor([[-1, -1], [-1, 1], [1, -1], [1, 1]]).expand(b, -1, -1)
    geom, bg = spec(g, b), background(g, b)
    c, at = wave(signs, geom, bg, name)
    o = torch.nn.functional.pad(c[:, :-1], (1, 0))
    up, dn = bg[2].repeat_interleave(4, 0).unbind(1)
    x = torch.stack([o, torch.maximum(c, o) + up, torch.minimum(c, o) - dn, c], 2)
    return x, signs.reshape(-1, 2).float(), at, geom[0]
