"""Two simultaneous observations with common and private innovations. Only views are passed to training."""

import numpy as np
import torch


def pair(rng, n, stress=False):
    k = int(rng.integers(5, 18))

    def curve():
        return np.stack(
            [
                np.interp(np.linspace(0, k - 1, 513), np.arange(k), v)
                for v in rng.normal(size=(n, k))
            ]
        )

    sigma = np.exp(0.45 * curve() + rng.uniform(-0.65, 0.65, (n, 1)))
    common = sigma * (
        rng.standard_t(7, sigma.shape) * 0.82 + rng.uniform(0, 0.15, (n, 1)) * curve()
    )

    def sensor():
        private = sigma * rng.uniform(0.13, 0.42, (n, 1)) * rng.normal(size=sigma.shape)
        eps = sigma * rng.normal(size=sigma.shape) * rng.uniform(0.15, 0.6, (n, 1))
        change = common + private + np.diff(eps, axis=1, prepend=0)
        gap = (
            rng.normal(size=sigma.shape) * (rng.random(size=sigma.shape) < 0.07) * sigma
        )
        spread = np.exp(
            rng.uniform(-0.6, 0.6, (n, 1)) + (0.8 if stress else 0.54) * curve()
        )
        high, low = rng.exponential(0.53, size=(2, n, 513)) * sigma * spread
        return np.stack((gap, change - gap, high, low), -1)

    return sensor(), sensor(), common


def data(rng, b):
    a, c, _ = pair(rng, b)
    old, new, twin = a[:, :512].copy(), a[:, 1:].copy(), c[:, 1:].copy()
    for x in (old, new, twin):
        x[:, 0, 0] = 0.0
    return (
        torch.from_numpy(old),
        torch.from_numpy(new),
        torch.from_numpy(twin),
        int(rng.choice([32, 64])),
    )
