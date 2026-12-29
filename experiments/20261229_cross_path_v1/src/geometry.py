"""Four orientations of two disjoint subpaths, in logarithmic OHLC units."""

import torch
from torch.nn import functional as F

TRAIN = (8, 16, 32)
EVAL = (12, 24, 28)
SIGNS = ((1, 1, -1, -1), (1, -1, 1, -1), (1, -1, -1, 1))


def flip(x):
    # time reversal and price reflection. The first open and last close stay fixed.
    pivot = x[:, :1, :1] + x[:, -1:, 3:]
    return pivot - x.flip(1)[:, :, [3, 2, 1, 0]]


def orbit(x, n):
    past, left, right = x[:, :-n], x[:, -n : -n // 2], x[:, -n // 2 :]
    a, b = flip(left), flip(right)
    return torch.stack(
        [
            torch.cat([past, i, j], 1)
            for i, j in ((left, right), (left, b), (a, right), (a, b))
        ],
        1,
    )


def two_views(x):
    # Adjacent pairs within a double-length, already closed history.
    return torch.stack([x[:, ::2], x[:, 1::2]], 1)


def contrast(x, k=2):
    return torch.einsum("...id,i->...d", x, x.new_tensor(SIGNS[k])) / 4


def signed_margin(c, ref, k=2):
    # Four choices of positive/negative. Raw candidate dot products.
    d = F.normalize(contrast(ref, k), dim=-1, eps=1.0e-8)
    scores = (c * d.unsqueeze(-2)).sum(-1)
    plus = [i for i, t in enumerate(SIGNS[k]) if t > 0]
    minus = [i for i, t in enumerate(SIGNS[k]) if t < 0]
    return (scores[..., plus, None] - scores[..., None, minus]).flatten(-2)


def loss(b, arm):
    a, c = b.unbind(1)
    # Both sides carry gradients; no per-candidate norm inside the contrast.
    if arm == "mismatch":
        c = c.roll(1, 0)

    def term(k):
        v = torch.cat([signed_margin(a, c, k), signed_margin(c, a, k)], 0)
        return F.softplus(-v).mean()

    if arm == "separate":
        return (term(0) + term(1)) / 2
    return term(2)


def shape(x, n, kind):
    # Never used in training. Simple evaluation conventions, not market labels.
    h = x[:, -n:].reshape(len(x), 2, n // 2, 4)
    if kind == "bow":
        # mean distance to the line through endpoints
        return (2 * h.mean((-1, -2)) - h[:, :, 0, 0] - h[:, :, -1, 3]).sign()
    if kind == "extrema":
        hi, lo = h[:, :, :, 1], h[:, :, :, 2]

        def at(y):
            a = y == y.amax(-1, keepdim=True)
            return (a * y.new_tensor(range(y.size(2)))).sum(-1) / a.sum(-1)

        return (at(-lo) - at(hi)).sign()
    raise ValueError(kind)
