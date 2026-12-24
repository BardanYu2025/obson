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


def bend(g, b, n=512):
    """Reflect the long trend but keep both candidate neighborhoods intact.
    The extra small bodies move independently. They never modify an endpoint."""
    t = torch.arange(n)
    L = n - 1
    cases = []
    for _ in range(b):
        a = int(torch.randint(n // 5, n // 3, (1,), generator=g))
        h = float(torch.randint(4, 10, (1,), generator=g))
        amp = float(torch.randint(1, 4, (1,), generator=g)) / 4
        polarity = 1 if int(torch.randint(2, (1,), generator=g)) else -1
        c = torch.minimum(t / a, (L - t) / (L - a)) * h
        for k in [a, L - a]:
            c[k - 3 : k + 4] = h
        for pivot, spine in ((a, c), (L - a, c.flip(0))):
            spine = spine.clone()
            spine[n // 2 - 2 : n // 2 + 2] = spine[n // 2 - 1 : n // 2 + 1].mean()
            for centre in [10, n - 11]:
                spine[centre - 1 : centre + 2] = spine[centre]
            for direction in (1, -1):
                v = spine * polarity
                body = torch.zeros_like(c)
                body[n // 2] = direction * amp
                body[10] = body[n - 11] = -direction * amp / 2
                o = v - body / 2
                close = v + body / 2
                # Same high/low for both payload polarities.
                x = torch.stack(
                    [o, v + body.abs() / 2 + 0.25, v - body.abs() / 2 - 0.25, close], 1
                )
                cases.append((x, pivot))
    return torch.stack([r for r, k in cases]), torch.tensor([k for r, k in cases])
