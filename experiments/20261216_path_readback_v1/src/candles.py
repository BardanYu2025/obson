"""Generate independent legal log-price series. The two halves share no windows."""

import json
from pathlib import Path
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
C = json.loads((ROOT / "configs/plan.json").read_text())


def random_path(gen, b, n):
    def noise(*dims):
        return torch.randn(*dims, generator=gen)

    def level():
        return F.interpolate(noise(b, 1, 12), n, mode="linear", align_corners=False)[
            :, 0
        ]

    # A mixture of local trends, quiet stretches, jump gaps and reversals.
    vol = (noise(b, 1) * 0.34 + 0.35 * level()).clamp(-1.25, 1.25).exp()
    jumps = (torch.rand(b, n, generator=gen) < 0.025) * noise(b, n) * 1.5
    step = (noise(b, n) + 0.23 * level()) * vol
    body = step.round() * 0.25 + step * 0.75
    body[torch.rand(b, n, generator=gen) < 0.12] = 0
    close = (body + jumps).cumsum(1)
    op = close - body
    wicks = noise(b, n, 2).abs() * vol[:, :, None] * 0.44
    return torch.stack(
        [
            op,
            torch.maximum(op, close) + wicks[:, :, 0],
            torch.minimum(op, close) - wicks[:, :, 1],
            close,
        ],
        2,
    )


def addresses(gen, b, n):
    a = torch.randint(8, 256 - n - 4, (b,), generator=gen)
    e = torch.randint(260, 512 - n - 7, (b,), generator=gen)
    return torch.stack([a, e], 1)


def query_table(gen, b):
    return torch.stack(
        [torch.randint(0, 513 - n, (b,), generator=gen) for n in C["lengths"]], 1
    )


def inputs(raw):
    return torch.cat([raw, torch.ones_like(raw[:, :, :1])], 2)


def batch(gen, index):
    b = C["batch"]
    x = random_path(gen, b, 513)
    # Consume the identical RNG draws used for random addresses and card swaps.
    query_table(gen, b)
    addresses(gen, b, C["lengths"][index % 3])
    torch.randint(0, 2, (b,), generator=gen)
    old = x[:, :512] - x[:, :1, :1]
    now = x[:, 1:] - x[:, 1:2, :1]
    return dict(old=old, now=now, offset=x[:, 1, 0] - x[:, 0, 0])
