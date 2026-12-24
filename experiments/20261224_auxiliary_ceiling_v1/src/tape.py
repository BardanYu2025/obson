"""Deterministic synthetic log prices in units of 1 log basis point."""

import torch

N = 16
SCALES = (4, 8, 16)
TRAIN = tuple((i, i + k) for k in SCALES for i in range(0, N, k))
NEW = ((1, 7), (9, 15), (3, 13))
SIGNS = ((1, 1), (1, -1), (-1, 1), (-1, -1))


def walk(size, gen):
    # Some persistence, some reversals, separate one-bar jumps and zero bodies.
    def r(low, high):
        return torch.randint(low, high + 1, (size, N), generator=gen)

    drift = torch.randint(-1, 2, (size, 4), generator=gen).repeat_interleave(4, 1)
    body = r(-2, 2) + drift
    gap = r(-2, 2) * (r(0, 7) == 0)
    gap[:, 0] = 0
    close = (gap + body).cumsum(1)
    op = close - body
    hi = torch.maximum(op, close) + r(0, 4)
    lo = torch.minimum(op, close) - r(0, 4)
    return torch.stack((op, hi, lo, close), -1).float()


def quartet(size, gen, unseen=False):
    x = walk(size, gen)
    pairs = NEW if unseen else TRAIN
    # Draw each training scale equally often in expectation.
    if not unseen:
        pairs = tuple(pair for pair in TRAIN for _ in range((pair[1] - pair[0]) // 4))
    seg = torch.tensor(pairs)[torch.randint(len(pairs), (size,), generator=gen)]
    half = (seg[:, 1] - seg[:, 0]) // 2
    base = seg[:, 0]
    j = torch.arange(size)
    offset = torch.rand((2, size), generator=gen)
    left, right = base + (half * offset[0]).long(), base + half + (half * offset[1]).long()
    x = x[:, None].expand(-1, 4, -1, -1).clone()
    signs = torch.tensor(SIGNS)
    for k, pos in enumerate((left, right)):
        t = torch.randint(1, 4, (size, 1), generator=gen)
        shift = t * signs[None, :, k]
        x[j, :, pos, 1] += (t + shift).float()
        x[j, :, pos, 2] += (-t + shift).float()
    return x


def scale(x):
    # x [...,n,4]. Identical in each quartet by construction.
    r = (x[..., 1] - x[..., 2]).sum(-1)
    g = (x[..., 1:, 0] - x[..., :-1, 3]).abs().sum(-1)
    return torch.where(r + g > 0, (r + g) / N, 1.0)


def response(y):
    return (y[:, 0] - y[:, 1] - y[:, 2] + y[:, 3]) / 4


def questions(x, intervals):
    """High, low, greatest later high over earlier low and vice versa. No intrabar order."""
    out = []
    for left, r in intervals:
        u, d = x[..., left:r, 1], x[..., left:r, 2]
        up = u[..., 1:] - d[..., :-1].cummin(-1).values
        down = u[..., :-1].cummax(-1).values - d[..., 1:]
        out += [u.amax(-1), d.amin(-1), up.amax(-1), down.amax(-1)]
    return torch.stack(out, -1)


def training_tape(steps, parents, seed):
    g = torch.Generator().manual_seed(seed)
    q = quartet(steps * parents, g).view(steps, parents, 4, N, 4)
    s = scale(q)
    assert torch.equal(s, s[:, :, :1].expand_as(s))
    x = q / s[..., None, None]
    return x, questions(x, TRAIN)


def direct_loss(pred, x):
    err = pred - x
    return (err.abs().sum() + (err[..., 1:] - err[..., :1]).abs().sum()) / (len(x) * (7 * N - 1))
