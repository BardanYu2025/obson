"""Local shape discrimination. No training targets, no class-specific heads."""

import numpy as np
import torch
from .synthetic import train_batch


def local_cases(count=768, seed=725618):
    # A pulse and its reversal, always separated by an even lag. Within the
    # aligned cases B (even candles) changes in the candidate, leaving A fixed.
    rng = np.random.default_rng(seed)
    _, q, *_ = train_batch(rng, count)
    _, a, *_ = train_batch(rng, count)
    q = q.numpy()
    a = a.numpy()
    label = rng.integers(0, 2, size=count)
    slots = np.arange(count)
    starts = 16 * rng.integers(1, 30, size=count) + 8 * (slots % 2)
    ix = starts[:, None] + np.arange(16)
    amplitudes = rng.uniform(2.5, 5.0, size=(2, count))
    sign = rng.choice([-1, 1], size=count)
    first = rng.choice([1, 3, 5], size=count)
    # Dissimilar instrument/level and independent noise, no common pulse bar.
    offset = rng.choice([-1, 1], size=count) * rng.choice([1, 3], size=count)
    query = np.where(
        (first + offset < 0) | (first + offset > 7), first - offset, first + offset
    )
    for data in (q, a):
        data[slots[:, None], ix, 0] = 0
        data[slots[:, None], ix, 1] = rng.normal(0, 0.35, (count, 16))
        data[slots[:, None], ix, 2:] = rng.exponential(0.4, (count, 16, 2))

    def pulse(x, pos, amp):
        x[slots, starts + pos, 1] = amp
        x[slots, starts + pos + 8, 1] = -amp

    pulse(q, query, sign * amplitudes[0])
    pulse(a, first, sign * amplitudes[1] * (1 - 2 * label))
    a[slots, starts + first + 8, 2:] = a[slots, starts + first, 2:]
    b = a.copy()
    pulse(b, first, -sign * amplitudes[1] * (1 - 2 * label))
    return np.stack([q, a, b], 1), ix, label


def local_score(x, ix, label):
    # Only the addressed coordinates. Center each part over the asked range.
    a = x.reshape(len(ix), 3, 512, 4)[
        np.arange(len(ix))[:, None, None], np.arange(3)[None, :, None], ix[:, None, :]
    ]
    g, b, u, d = a.transpose(3, 0, 1, 2)

    def choose(v):
        v = v - v.mean(2, keepdims=True)
        v = v.reshape(len(ix), 3, -1)
        v = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.0e-12)
        gap = (v[:, 0] * (v[:, 1] - v[:, 2])).sum(-1) * (1 - 2 * label)
        return np.where(abs(gap) < 1e-10, 0.5, (gap > 0).astype(float))

    return np.stack(
        [
            choose(u - d),
            choose(np.stack((g, b, (u - d) / np.sqrt(2)), axis=-1)),
            choose(g + b),
        ]
    )


def local_fixed(x, ix, label):
    # Include a direct formula competitor, not charged as a learned feature.
    y = x.reshape(-1, 512, 4).copy()
    ret = y[:, :, 0] + y[:, :, 1]
    y[:, :, 2] = np.cumsum(ret, 1)
    y[:, :, 3] = 0.0
    full = local_score(y, ix, label)[0]
    simple = local_score(np.arcsinh(x), ix, label)
    return np.vstack([simple, full])


def probe_pairs(controls):
    # Paired bootstrap over episodes, separated at the two boundary offsets.
    def interval(v):
        rng = np.random.default_rng(61201)
        return [
            float(v.mean()),
            *np.quantile(
                rng.choice(v, (3000, len(v))).mean(1), [0.025, 0.975]
            ).tolist(),
        ]

    return {
        k: dict(aligned=interval(v[::2]), shifted=interval(v[1::2]), all=interval(v))
        for k, v in controls.items()
    }


@torch.no_grad()
def intervened(memory):
    rng = np.random.default_rng(44623)
    x = train_batch(rng, 64)[1]
    x[:, 3, 2:] = x[:, 1, 2:]
    y = x.clone()
    y[:, [1, 3], :2] = y[:, [3, 1], :2]
    z1 = memory(x).view(-1, 512, 4)
    z2 = memory(y).view(-1, 512, 4)
    diff = (z1 - z2).abs()
    return dict(
        wick_odd_change=float((diff[:, :, 2:].amax((1, 2)) > 1.0e-10).double().mean()),
        other_rows_median=float(
            ((diff.amax(2) > 1.0e-10).sum(1) - 2).double().median()
        ),
    )
