"""Anonymous, entirely artificial nested charts. No file or market loader."""

import numpy as np
import torch
from model import relative, N
from zoom import layout, outcomes


def make(n, width, seed):
    rng = np.random.default_rng(seed)
    group = np.arange(n) % 4
    r = rng.normal(size=(n, 32 * width))
    r[group == 1] += rng.choice([-0.14, 0.14], size=((group == 1).sum(), 1))
    # Retracing over four broad intervals; within any one interval the
    # per-step correction is constant. Avoid a forced last-bar jump.
    a = r[group == 2].reshape(-1, 4, 8 * width)
    r[group == 2] = (a - a.mean(-1, keepdims=True)).reshape(-1, 32 * width)
    # Alternating stretches of smoother movement and choppier movement.
    eps = r[group == 3].copy()
    rho = rng.choice([-0.65, 0.65], size=(len(eps), 8)).repeat(4 * width, 1)
    for j in range(1, 32 * width):
        eps[:, j] = 0.759934 * eps[:, j] + rho[:, j] * eps[:, j - 1]
    r[group == 3] = eps
    amp = np.exp(rng.normal(size=(n, 1)).clip(-2, 2) * 0.38)
    step = np.rint(amp * 4 * r)
    gap = np.rint(rng.normal(size=r.shape) * amp * 2) * (rng.random(r.shape) < 0.04)
    c = 100000 + (step + gap).cumsum(1)
    o = c - step
    h = np.maximum(o, c) + np.rint(abs(rng.normal(size=c.shape)) * amp * 1.8)
    l = np.minimum(o, c) - np.rint(abs(rng.normal(size=c.shape)) * amp * 1.8)
    assert l.min() > 0
    return np.stack((o, h, l, c), axis=-1).reshape(n, 32, width, 4)


def tensor(p):
    return relative(torch.from_numpy(p).double(), torch.full((len(p),), N))[0]


def sample(n, width, seed):
    a = make(n, width, seed)
    p = layout(a)
    return tensor(p), torch.from_numpy(outcomes(a, False))
