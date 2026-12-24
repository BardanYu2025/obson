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


def build(body, tails):
    c = body.cumsum(1)
    o = c - body
    up, dn = tails.unbind(2)
    return torch.stack([o, torch.maximum(o, c) + up, torch.minimum(o, c) - dn, c], 2)


def hide(body, tails, hidden):
    # No original levels, ranges or suffix opens survive this operation.
    return build(body.masked_fill(hidden, 0), tails.masked_fill(hidden[:, :, None], 0))


def scenes(g, b, n, kind):
    assert n in (128, 512)
    assert kind in ("train", "probe", "check", "long", "change", "null")
    # Positions paired by equal bar number in the two halves. The second
    # half of each half can have its own relation. Each quarter sums to zero.
    k = n // 8

    def coins():
        return torch.randint(2, (b, 2, k), generator=g) * 2 - 1

    a = coins()
    err = torch.randint(8 if kind != "null" else 2, (b, 2, k), generator=g)
    sign = (err > 0) * 2 - 1
    amp = (
        torch.randint(1, 4, (b, 2, k), generator=g) if kind in ("long", "change") else 1
    )
    ids = torch.rand(b, 2, 2 * k, generator=g).argsort(-1)

    def balance(v):
        return torch.cat([v, -v], -1).gather(2, ids).reshape(b, -1)

    x = balance(a * amp)
    y = balance(a * amp * sign)
    if kind == "change":
        y[:, n // 4 :] *= -1
    # The two positions with opposite increments are always hidden together.
    mask = balance((torch.arange(k).expand(b, 2, -1) < k // 2).int()).bool()
    tails = torch.randint(0, 3, (b, n, 2), generator=g).float()
    side = torch.randint(2, (b, 1), generator=g).bool()
    hidden = torch.cat([side & mask, ~side & mask], 1)
    if kind in ("train", "probe"):
        flip = torch.randint(2, (b, 2), generator=g) * 2 - 1
    else:
        flip = torch.tensor([[-1, -1], [-1, 1], [1, -1], [1, 1]]).repeat(b, 1)
        x, y, hidden, tails = [v.repeat_interleave(4, 0) for v in [x, y, hidden, tails]]
    body = torch.cat([x * flip[:, :1], y * flip[:, 1:]], 1).float()
    return build(body, tails), hide(body, tails, hidden), hidden, flip.prod(1).float()
