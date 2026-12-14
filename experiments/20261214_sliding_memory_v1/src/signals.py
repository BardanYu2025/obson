"""Synthetic log OHLC in arbitrary units. No input files or market loader."""

from itertools import product
import numpy as np
import torch

# Left/right members have identical entire OHLC multisets. Pulse shape only.
SWAPS = {
    "order": [[1, 0, -1, 0, 1, 0, -1, 0, 0, 0, 0], [-1, 0, 1, 0, -1, 0, 1, 0, 0, 0, 0]],
    "duration": [
        [1, 1, 1, 0, -1, -1, 0, 1, 0, -1, 0],
        [1, 1, 0, -1, -1, 0, 1, 1, 0, -1, 0],
    ],
    "recurrence": [
        [1, 0, 1, 0, -1, 0, -1, 0, 0, 0, 0],
        [1, 0, -1, 0, 1, 0, -1, 0, 0, 0, 0],
    ],
}


def templates():
    held = {tuple(y) for q in SWAPS.values() for y in q}
    held.update(tuple(-np.array(y)) for v in SWAPS.values() for y in v)
    all_patterns = set()
    for lengths in product(range(1, 5), repeat=4):
        if sum(lengths) > 7:
            continue
        for signs in product([-1, 1], repeat=4):
            pulse = []
            for a, n in zip(signs, lengths, strict=True):
                pulse += [a] * n + [0]
            all_patterns.add(tuple(pulse + [0] * (11 - len(pulse))))
    return np.array(sorted(all_patterns - held), dtype="f")


PATTERNS = templates()


def candles(c):
    o = np.concatenate([c[:, :1], c[:, :-1]], axis=1)
    return np.stack((o, np.maximum(o, c), np.minimum(o, c), c), axis=-1)


def make(stream, step, n, question=None, blocks=32):
    # Arrays cover the 513 completed bars, including the common first-parent lead.
    rng = np.random.default_rng([stream, step])
    base = rng.uniform(-0.38, 0.38, (n, blocks, 1)).astype("f")
    amp = rng.uniform(0.72, 1.28, (n, blocks, 1)).astype("f")
    scale = rng.uniform(0.45, 0.9, (n, blocks, 1)).astype("f")
    orientation = rng.choice([-1.0, 1.0], (n, blocks, 1)).astype("f")
    tails = PATTERNS[rng.integers(len(PATTERNS), size=(n, blocks))].copy()
    tag = rng.uniform(0.1, 0.95, (n, 1)).astype("f")
    head = orientation * np.array([1, 0, -1, 0, 0], dtype="f")
    initial = base[:, 0, 0:1]

    def compose(marker):
        c = base + amp * np.concatenate((head, tails * scale), axis=-1)
        raw = candles(np.concatenate((initial, c.reshape(n, blocks * 16)), axis=1))
        raw[:, 5::16, 1] = base[:, :, 0] + amp[:, :, 0] * marker
        return raw

    if question is None:
        x = compose(tag)
        # No symmetry, pulse identifiers or explicit labels for the walk component.
        m = n // 3
        c = rng.normal(size=(m, blocks * 16 + 1)).astype("f").cumsum(1)
        bars = candles(c)
        bars[:, :, 1] += rng.exponential(0.25, c.shape)
        bars[:, :, 2] -= rng.exponential(0.25, c.shape)
        x[:m] = bars
        start = rng.integers(1, 449, n)
        return torch.from_numpy(x), torch.from_numpy(start)
    idx = np.arange(n)
    block = rng.integers(3, 29, n)
    offset = rng.integers(16, 33, n)
    start = 1 + block * 16 - offset
    pair = []
    for member in SWAPS[question]:
        tails[idx, block] = member
        pair.append((compose(tag), compose(1.05 - tag)))
    # [pair,member,marker,513,4]. All marker variants alter only the upper shadow.
    x = np.stack([np.stack(variants, axis=1) for variants in pair], axis=1)
    return torch.from_numpy(x), torch.from_numpy(start), torch.from_numpy(offset)


def crop(x, start, length=64):
    pos = start[:, None] + torch.arange(length, device=x.device)
    return x[torch.arange(len(x), device=x.device)[:, None], pos]


def normalize(x):
    lo = x[:, :, 2].amin(1)
    span = (x[:, :, 1].amax(1) - lo).clamp_min(1e-6)
    p = (x - lo[:, None, None]) / span[:, None, None]
    g = torch.zeros_like(p[:, :, 0])
    g[:, 1:] = p[:, 1:, 0] - p[:, :-1, 3]
    valid = torch.ones_like(g)
    valid[:, 0] = 0
    return torch.cat((p, g[..., None], valid[..., None]), dim=-1), lo, span


def pack(x, start):
    # position is zero based in each parent. No duplicated independently normalized child.
    parent = torch.cat((x[:, :512], x[:, 1:]))
    child = crop(x, start)
    p, lo, r = normalize(parent)
    s, a, b = normalize(child)
    place = torch.stack(((a.repeat(2) - lo) / r, b.repeat(2) / r), dim=1)
    return p, s, torch.cat((start, start - 1)), place
