"""Deterministic OHLC recombination in one shared price coordinate system."""

import torch


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def legal(p):
    o, h, low, c = p.unbind(-1)
    return (
        torch.isfinite(p).all(-1)
        & (h >= torch.maximum(o, c))
        & (low <= torch.minimum(o, c))
    )


def merge(left, right):
    return torch.stack(
        (
            left[..., 0],
            torch.maximum(left[..., 1], right[..., 1]),
            torch.minimum(left[..., 2], right[..., 2]),
            right[..., 3],
        ),
        -1,
    )


def details(left, right):
    return torch.stack(
        (
            left[..., 3],
            right[..., 0],
            left[..., 1] - right[..., 1],
            left[..., 2] - right[..., 2],
        ),
        -1,
    )


def split(p, raw):
    # The model would give four unconstrained values per actual bifurcation.
    o, h, low, c = p.unbind(-1)
    x, y, dh, dl = raw.unbind(-1)
    x, y = x.clamp(low, h), y.clamp(low, h)
    lh = torch.maximum(o.maximum(x), h + dh.clamp_max(0))
    rh = torch.maximum(y.maximum(c), h - dh.clamp_min(0))
    ll = torch.minimum(o.minimum(x), low + dl.clamp_min(0))
    rl = torch.minimum(y.minimum(c), low - dl.clamp_max(0))
    return torch.stack((o, lh, ll, x), -1), torch.stack((y, rh, rl, c), -1)


def intervals(n, width):
    # Nested equal-duration (in bars) intervals. Drop empty nodes.
    return [
        (lo, hi)
        for i in range(width)
        if (lo := i * n // width) < (hi := (i + 1) * n // width)
    ]


def edges(n, width):
    a = intervals(n, width)
    b = intervals(n, 2 * width)
    i = 0
    for j, (lo, hi) in enumerate(a):
        require(b[i][0] == lo, "broken left edge")
        if b[i][1] == hi:
            yield j, i, None
            i += 1
        else:
            require(b[i][1] == b[i + 1][0] and b[i + 1][1] == hi, "broken right edge")
            yield j, i, i + 1
            i += 2
    require(i == len(b), "extra child")


def aggregate(x, width):
    # x [n,4]. Independent time-bin oracle for the synthetic checks.
    n = len(x)
    k = torch.arange(1, n + 1, dtype=torch.int64)
    idx = (k * width - 1) // n
    _, group = torch.unique_consecutive(idx, return_inverse=True)
    count = min(n, width)

    def reduce(v, op):
        return v.new_zeros(count).scatter_reduce(
            0, group, v, reduce=op, include_self=False
        )

    return torch.stack(
        (
            x[reduce(k - 1, "amin"), 0],
            reduce(x[:, 1], "amax"),
            reduce(x[:, 2], "amin"),
            x[reduce(k - 1, "amax"), 3],
        ),
        -1,
    )
