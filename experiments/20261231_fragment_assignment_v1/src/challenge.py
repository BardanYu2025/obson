"""Paired interventions, never supplied to training."""

import numpy as np
import torch
from base import ensure


def generate(seed, n, case):
    g = np.random.default_rng(seed)
    # independent nuisance paths. Opposite order in the second pair.
    t = np.arange(n * 2)
    direction = np.repeat(g.choice([-1.0, 1.0], n), 2) * np.tile([1.0, -1.0], n)
    size = g.integers(3, 7, (2 * n, 1))
    ramp = direction[:, None] * size
    delta = np.zeros((n * 2, 2, 32))
    off = g.integers(-1, 2, n * 2)
    base = 8 + off
    delta[:, :, :4] = ramp[:, :, None]
    delta[:, :, 16:20] = -ramp[:, :, None]
    up = g.integers(1, 4, (n * 2, 1, 32)).repeat(2, axis=1)
    low = g.integers(1, 4, (n * 2, 1, 32)).repeat(2, axis=1)
    # Same collars, so shape-only patches cannot tell which plateau is higher.
    up[:, :, 4:16] = up[:, :, 20:32] = 2
    low[:, :, 4:16] = low[:, :, 20:32] = 2
    event = g.integers(2, 6, n * 2)
    fixed = case.startswith("fixed_")
    case = case.removeprefix("fixed_")
    if case == "wick":
        a, b = [0] * 4, [0] * 4
    elif case == "turn":
        a, b = [1, 1, -1, -1], [0] * 4
    elif case == "chop":
        a, b = [1, -1, 1, -1], [1, 1, -1, -1]
    else:
        raise ValueError(case)
    for j in range(2):
        where = base + 16 * ((direction < 0).astype(int) ^ j)
        other = np.where(where < 16, where + 16, where - 16)
        for k in range(4):
            delta[t, j, where + k] = event * a[k]
            delta[t, j, other + k] = event * b[k]
        if case == "wick":
            up[t, j, where + 1] += event + 4
    close = delta.cumsum(2)
    op = close - delta
    if fixed:
        # Keep every open fixed, including opens inside the changed motif.
        # The loss never sees these separate stress charts.
        op[:, :, 4:16] = op[:, :, 4:5]
        op[:, :, 20:32] = op[:, :, 20:21]
        ensure(np.array_equal(op[:, 0], op[:, 1]), "open leak")

    log = np.stack(
        [op, np.maximum(op, close) + up, np.minimum(op, close) - low, close], 3
    )
    ensure((close[:, :, -1] == 0).all(), "endpoint")
    ensure(
        np.array_equal(np.sort(delta[:, 0], axis=-1), np.sort(delta[:, 1], axis=-1)),
        "marginal",
    )
    # Levels are in log bp. This preserves local price ratios exactly.
    bars = 10000 * np.exp(log.reshape(-1, 32, 4) / 1e4)
    return torch.from_numpy(bars), base, direction, event


def compare(v):
    w = v.double().reshape(-1, 4, v.shape[-1])
    a, b = w[:, 0] - w[:, 1], w[:, 2] - w[:, 3]
    dot = (a * b).sum(1)
    ca = dot / (a.norm(dim=1) * b.norm(dim=1)).clamp_min(1.0e-12)
    return dict(
        rate=float(
            (ca > 1.0e-6).double().mean() + 0.5 * (ca.abs() <= 1.0e-6).double().mean()
        ),
        median=float(ca.median()),
        norm=float(a.norm(dim=1).median()),
        block_rates=((ca > 1.0e-6).double() + 0.5 * (ca.abs() <= 1.0e-6).double())
        .view(-1, 32)
        .mean(1)
        .tolist(),
    )
