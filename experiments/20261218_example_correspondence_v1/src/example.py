"""Independent realizations sharing an unobserved varying process.
Never pass a latent probability to a neural function."""

import torch


def gen(s):
    return torch.Generator().manual_seed(s)


def series(rate, g):
    # within each episode momentum varies; signs have symmetric marginals.
    direction = torch.where(
        torch.rand(rate.shape, generator=g) < rate, 1.0, -1.0
    ).cumprod(-1)
    direction = direction * torch.where(
        torch.rand((*rate.shape[:-1], 1), generator=g) > 0.5, 1.0, -1.0
    )
    size = 0.2 + 0.8 * torch.rand(rate.shape, generator=g)
    upper = 0.25 * torch.rand(rate.shape, generator=g)
    lower = 0.25 * torch.rand(rate.shape, generator=g)
    ret = direction * size
    return torch.stack(
        [torch.zeros_like(ret), ret.relu() + upper, ret.clamp_max(0) - lower, ret], -1
    )


def integrate(dx):
    close = dx[..., 3]
    prev = close.cumsum(1) - close
    return dx + prev[:, :, None]


def training(g):
    p = 0.06 + 0.88 * torch.rand(4, 8, 4, generator=g)
    p = p.repeat_interleave(16, -1)

    def view():
        dx = series(p, g).reshape(4, 512, 4)
        return integrate(torch.cat([torch.zeros(4, 1, 4), dx], 1))

    return view(), view(), torch.rand(4, 512, generator=g) > 0.3


def tests(g, count=512):
    # Two nonoverlapping 96-bar pieces, separated by at least 256 starts.
    # One address has half A then half B. Second address reverses EXACT
    # same 48-bar observations before integration; query generated independently.
    start = torch.randint(0, 97, (count,), generator=g)
    end = torch.randint(352, 417, (count,), generator=g)
    ix = torch.stack([start, end], 1)[:, :, None] + torch.arange(96)
    which = torch.rand(count, 1, generator=g) > 0.5
    same = 0.7 + 0.2 * torch.rand(count, 1, generator=g)
    p = torch.where(which, same, 1 - same)
    rate = torch.cat([p, 1 - p], 1).repeat_interleave(48, -1)
    dx = series(torch.full((count, 512), 0.5), g)

    def parts():
        t = series(rate.view(count, 2, 48), g)
        return torch.stack([t.flatten(1, 2), t.flip(1).flatten(1, 2)], 1)

    src = parts()
    dx[torch.arange(count)[:, None, None], ix] = src
    # Permuting which query is presented first changes no score. Each is
    # encoded individually, without any time key or original history context.
    return integrate(dx), integrate(parts().flatten(0, 1)), ix
