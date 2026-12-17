"""No assessment identities, phase names or generated class labels enter fitting."""

import numpy as np
import torch
from .synthetic import observations


def data(rng, b):
    count = int(rng.integers(6, 21))

    def field():
        return np.stack(
            [
                np.interp(np.linspace(0, count - 1, 513), np.arange(count), r)
                for r in rng.normal(size=(b, count))
            ]
        )

    # A range of drift strengths including absence of drift.
    scale = np.exp(0.60 * field() + rng.uniform(-0.85, 0.85, (b, 1)))
    trend = rng.uniform(0.0, 0.72, (b, 1)) * field()
    trend[rng.random(b) < 0.33] = 0.0
    raw = observations(rng, trend * scale, scale)
    old, new = raw[:, :512].copy(), raw[:, 1:].copy()
    old[:, 0, 0] = new[:, 0, 0] = 0.0
    return torch.from_numpy(old), torch.from_numpy(new), int(rng.choice([32, 64]))
