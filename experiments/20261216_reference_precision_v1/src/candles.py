"""Generate independent legal log-price series. Synthetic neural models only."""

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
