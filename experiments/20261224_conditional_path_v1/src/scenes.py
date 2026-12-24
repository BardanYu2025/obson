import torch
from .identity import CFG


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


def cases(n, bg, b=None):
    """Switch only the anchor close, then independently exchange two future-in-window bodies."""
    g = stream(CFG["cross_seed"] + n)
    b = b or CFG["controls"]
    out = []
    for _ in range(b):

        def draw(start, h):
            return int(torch.randint(start, h, (1,), generator=g))

        i = draw(1, n // 4)
        k = draw(n // 4 + 1, n // 2 - 1)
        j = draw(n // 2 + 1, n - 2)
        c = (torch.rand(n, generator=g) - 0.5) * 0.5
        c[[k, j, n - 1]] = torch.tensor([-1.0, 1.0, 0.0])
        c = c.repeat(4, 1)
        c[:, i] = torch.tensor([-2.0, -2.0, 2.0, 2.0])
        c[:, k + 1] = torch.tensor([2.0, -2.0, 2.0, -2.0])
        c[:, j + 1] = -c[:, k + 1]
        o = torch.zeros_like(c)
        o[:, 0] = -bg
        c[:, 0] = 0
        h = torch.maximum(o, c.abs()) + 0.25
        lo = torch.minimum(o, -c.abs()) - 0.25
        h[:, i] = 4
        q = torch.stack([o, h, lo, c], 2) + bg
        out.append(q)
    return torch.cat(out)
