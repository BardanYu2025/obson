"""All training and evaluation inputs are artificial. Never consume market bars."""

import torch
from .model import UNIT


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


def book(seed, families, n, case):
    """Crossed order and key. Return only artificial quotes, scoring locations and references.
    Each family contains 2 x 2 signs and both query types. Query never encodes a sign.
    """
    assert case in (
        "train",
        "short",
        "shift",
        "long",
        "decoy",
        "delete",
        "repeat",
        "double",
    )
    g = torch.Generator().manual_seed(seed)

    def rnd(hi, *dims):
        return torch.randint(hi, (families, *dims), generator=g)

    def expand(x):
        return x.repeat_interleave(8, dim=0)

    t = expand(31 + rnd(4))
    origin = expand(3500 + rnd(10000)).double()
    typ = torch.tensor([0, 1] * 4).repeat(families)
    sa = torch.tensor([1] * 4 + [-1] * 4).repeat(families)
    sb = torch.tensor([1, 1, -1, -1] * 2).repeat(families)
    power = expand(
        0.7 + torch.rand(families, 2, generator=g, dtype=torch.float64) * 0.65
    )
    latest = power * torch.stack((sa, sb), -1)
    row = torch.arange(len(t))
    key_order = expand(torch.rand(families, 4, generator=g).argsort(-1) // 2)
    distance = expand(9 + rnd(2))[:, None] + torch.arange(3, -1, -1) * 5
    surprise = expand(2 * rnd(2) - 1)
    if case == "shift":
        t = t + 32
        distance = distance + 9 + torch.arange(3, -1, -1) * 6
    if case == "long":
        t = t + 420
        distance = distance + 150 + torch.arange(3, -1, -1) * 65
    if case == "repeat":
        key_order = typ[:, None].expand(-1, 4)
    x = torch.zeros((len(t), n, 4), dtype=torch.float64)

    def write(at, y):
        x[row, at, 3] = y.double()
        x[row, at, 1] = torch.maximum(y, torch.zeros_like(y)).double() + 0.08
        x[row, at, 2] = torch.minimum(y, torch.zeros_like(y)).double() - 0.08

    for j in range(4):
        k = key_order[:, j]
        marker = 1.8 * (1 - 2 * k)
        more = (key_order[:, j + 1 :] == k[:, None]).any(-1)
        frequency = torch.where(more, -1, 1) if case != "repeat" else [1, -1, -1, 1][j]
        at = t - distance[:, j]
        write(at - 1, marker)
        write(at, latest[row, k] * frequency)
    if case == "decoy":
        write(t - 5, surprise * 2.4)
    if case != "delete":
        write(t + 3, (1 - 2 * typ) * 1.8)
    answer = latest[row, typ]
    if case == "double":
        # Both missing candles flat. The first cue is now also in the history available to the second query.
        write(t + 11, (2 * typ - 1) * 1.8)
    else:
        write(t, answer)
    p = (origin[:, None, None] * torch.exp(x * (UNIT / 1e4))).float()
    return p, t, answer, latest[row, 1 - typ]
