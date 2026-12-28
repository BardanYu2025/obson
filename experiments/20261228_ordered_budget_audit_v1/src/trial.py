import torch
from model import N, relative
K = 4
PROBE = 24


def walk(size, seed):
    g = torch.Generator().manual_seed(seed)

    def r(low, high):
        return torch.randint(low, high + 1, (size, N), generator=g)

    drift = torch.randint(-1, 2, (size, 8), generator=g).repeat_interleave(4, 1)
    body = r(-2, 2) + drift
    gap = r(-2, 2) * (r(0, 7) == 0)
    gap[:, 0] = 0
    c = (gap + body).cumsum(1)
    o = c - body
    h = torch.maximum(o, c) + r(0, 4)
    low = torch.minimum(o, c) - r(0, 4)
    return torch.stack([o, h, low, c], -1).float()


def inputs(rows):
    quote = 100 * torch.exp(rows.double() / 1e4)
    return relative(quote, torch.full((len(rows),), N))


def label(x):
    # Never used for the encoder, scale calibration or supervised head.
    c = x[:, -PROBE:].reshape(len(x), 2 * K, -1, 4)
    a = c[:, :K, :, 1].amax(-1).unsqueeze(-1)
    low = c[:, K:, :, 2].amin(-1).unsqueeze(1)
    h = c[:, K:, :, 1].amax(-1).unsqueeze(1)
    return ((a > low) & (a < h)).float() - ((a < low) | (a > h)).float()
