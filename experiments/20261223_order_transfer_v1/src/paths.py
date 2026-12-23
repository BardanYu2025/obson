"""All training and evaluation inputs are artificial. Never consume market bars."""

import torch
from .model import UNIT


def panel(seed, families, n, condition):
    # Four matched histories per family. In the two motifs only
    # signed order changes. No order bits, group id or target address enter the net.
    g = torch.Generator().manual_seed(seed)

    def uniform(low, high, *size):
        return low + (high - low) * torch.rand(*size, generator=g, dtype=torch.float64)

    def rand(low, high):
        return torch.randint(low, high, (families,), generator=g)

    if condition == "long":
        left, right = rand(144, 193), rand(144, 193)
        mid = rand(207, n - 207)
    elif condition in ("far", "aligned", "absent", "decoy"):
        left, right = rand(11, 15), rand(11, 15)
        mid = rand(17, n - 17)
        if condition != "far":
            left, right = left - 7, right - 7
    else:
        left, right = rand(4, 8), rand(4, 8)
        mid = rand(9, n - 9)
    base = rand(3000, 15000).double()
    e = uniform(-0.24, 0.24, families, n, 4)
    o, c = e[..., 0], e[..., 1]
    o[:, 0] = 0.0
    c[:, 1::4] = c[:, ::4][:, : c[:, 1::4].size(1)]
    q = torch.stack(
        (
            o,
            torch.maximum(o, c) + e[..., 2].abs(),
            torch.minimum(o, c) - e[..., 3].abs(),
            c,
        ),
        -1,
    )
    q = q.repeat_interleave(4, 0)
    a = torch.tensor([1, 1, -1, -1], dtype=torch.float64).repeat(families)
    b = torch.tensor([1, -1, 1, -1], dtype=torch.float64).repeat(families)
    rows = torch.arange(len(q))
    t = mid.repeat_interleave(4)
    for addr, sign in ((mid - left, a), (mid + right, b)):
        pos = addr.repeat_interleave(4)
        h = uniform(0.8, 1.4, families).repeat_interleave(4)
        for delta in (0, 1):
            q[rows, pos + delta] = torch.stack(
                (sign * 0, h + 0.2, -h - 0.2, sign * h * (1 - 2 * delta)), -1
            )
    s = a * b
    if condition == "absent":
        # Replace the entire right signal, independent of orientation.
        pos = (mid + right).repeat_interleave(4)
        q[rows, pos] = 0
        q[rows, pos + 1] = 0
    y = s + uniform(-0.09, 0.09, families).repeat_interleave(4)
    q[rows, t] = torch.stack((s * 0, s * 0 + 1.5, s * 0 - 1.5, y), -1)
    if condition == "decoy":
        z = rand(0, 2).repeat_interleave(4).double() * 4 - 2
        q[rows, t + 13] = torch.stack((z * 0, z * 0 + 2.2, z * 0 - 2.2, z), -1)
    p = base.repeat_interleave(4)[:, None, None] * torch.exp(q * (UNIT / 1e4))
    return p, t, s


def general(seed, rows, n):
    g = torch.Generator().manual_seed(seed)

    def noise():
        return torch.randn(rows, n, generator=g, dtype=torch.float64)

    v = noise()
    c = (v * 0.72).round().cumsum(1)
    o = torch.nn.functional.pad(c[:, :-1], (1, 0))
    y = torch.stack(
        (
            o,
            torch.maximum(o, c) + noise().abs().round(),
            torch.minimum(o, c) - noise().abs().round(),
            c,
        ),
        -1,
    )
    return y + torch.randint(3000, 15000, (rows, 1, 1), generator=g)
