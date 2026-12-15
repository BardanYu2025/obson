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


def twins(gen, b, n):
    # Two independent bridges with the exact same O,H,L,C summary.
    x = random_path(gen, b, 513)
    start = addresses(gen, b, n)
    rows = torch.arange(b)
    ref = x[rows, start[:, 0], 3]
    heights = (0.5 + torch.rand(b, 2, generator=gen)) * n**0.5
    for offset in start.T:
        raw = random_path(gen, b, n)
        first = raw[:, 0, 0]
        last = raw[:, -1, 3]
        line = torch.lerp(first[:, None], last[:, None], torch.linspace(0, 1, n))
        v = raw - line[:, :, None]
        v[:, 0, 0] = 0
        v[:, -1, 3] = 0
        high = v[:, :, 1].amax(1)
        low = -v[:, :, 2].amin(1)
        if (high <= 0).any() or (low <= 0).any():
            raise ValueError("Degenerate bridge")
        v = torch.where(
            v > 0,
            (v / high[:, None, None]) * heights[:, 0, None, None],
            (v / low[:, None, None]) * heights[:, 1, None, None],
        )
        ix = offset[:, None] + 1 + torch.arange(n)
        shift = ref - x[rows, offset + n, 3]
        after = torch.arange(513)[None, :] >= (offset + n + 1)[:, None]
        x = x + after[:, :, None] * shift[:, None, None]
        x[rows[:, None], ix] = v + ref[:, None, None]
    return x, start


def query_table(gen, b):
    return torch.stack(
        [torch.randint(0, 513 - n, (b,), generator=gen) for n in C["lengths"]], 1
    )


def facts(v):
    o = v[:, 0, 0, None]
    close = v[:, :, 3]
    down = (close.cummax(1).values - close).amax(1)
    up = (close - close.cummin(1).values).amax(1)

    def side(mask):
        n = mask.shape[1]
        t = torch.arange(1, n + 1)
        ages = t - (t * ~mask).cummax(1).values
        entries = mask & ~F.pad(mask[:, :-1], (1, 0), value=False)
        return mask.float().mean(1), entries.float().mean(1), ages.amax(1) / n

    return torch.stack([down, up, *side(close > o), *side(close < o)], 1)


def labels(raw, starts):
    rows = torch.arange(len(raw))[:, None]
    return torch.stack(
        [
            facts(raw[rows, s[:, None] + torch.arange(n)])
            for s, n in zip(starts.T, C["lengths"], strict=True)
        ],
        1,
    )


def blind(x, start, n, phase, swap):
    # x is already relative to first open, which is always visible.
    ix = start[:, :, None] + torch.arange(n)
    row = torch.arange(len(x))[:, None, None]
    visible = torch.ones_like(x[:, :, :1])
    visible[row, start[:, :, None] + torch.arange(-2, n + 2)] = 0
    rem = (torch.arange(n) - phase) % 8
    visible[row, ix] = (rem < 2).float()[:, None]
    a = torch.cat([x * visible, visible], -1)
    b = x[row, ix[:, :, (rem == 4) | (rem == 5)]]
    b = b - b.mean((2, 3), keepdim=True)
    b = b / (b.square().mean((2, 3), keepdim=True) + 1e-6).sqrt()
    return (
        a,
        torch.where(swap[:, None, None, None], b.flip(1), b),
        1.0 - 2.0 * swap.float(),
    )


def inputs(raw):
    return torch.cat([raw, torch.ones_like(raw[:, :, :1])], 2)


def batch(gen, index):
    b = C["batch"]
    x = random_path(gen, b, 513)
    start = query_table(gen, b)
    n = C["lengths"][index % 3]
    pair = addresses(gen, b, n)
    swap = torch.randint(0, 2, (b,), generator=gen).bool()
    old = x[:, :512] - x[:, :1, :1]
    now = x[:, 1:] - x[:, 1:2, :1]
    a, card, sign = blind(now, pair, n, index % 8, swap)
    return dict(
        old=old,
        now=now,
        offset=x[:, 1:2, :1] - x[:, :1, :1],
        tests=start,
        truth=labels(x[:, 1:], start),
        n=n,
        pair=pair,
        masked=a,
        card=card,
        sign=sign,
    )
