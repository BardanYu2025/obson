"""Only independent synthetic log-close panels. No dataset or real-model access."""

import numpy as np
import torch


def generate(seed, step, n, kind, length=520):
    rng = np.random.default_rng([seed, step])
    base = rng.standard_normal((n, length))
    if kind == "iid":
        delta = base
    elif kind in ("variable", "mix"):
        # Volatility boundaries deliberately not aligned with 8-bar encoder cells.
        idx = np.arange(length)[None, :] + rng.integers(0, 31, (n, 1))
        section = idx // 31
        scale = np.exp(rng.uniform(-1.35, 1.35, (n, section.max() + 1)))
        scale = scale[np.arange(n)[:, None], section]
        delta = base * scale
        if kind == "mix":
            delta[::2] = base[::2]
    elif kind == "held":
        # Different volatility process and local sign dependence, never seen for training.
        m = (length - 1 + 46) // 47 + 2
        knots = rng.uniform(-1.2, 1.2, (n, m))
        clock = np.arange(length)[None, :] + rng.integers(0, 47, (n, 1))
        k = clock // 47
        t = clock / 47 - k
        rows = np.arange(n)[:, None]
        scale = np.exp((1 - t) * knots[rows, k] + t * knots[rows, k + 1])
        rho = rng.choice([-0.45, 0.45], (n, 1))
        delta = (
            scale
            * (base + rho * np.pad(base[:, :-1], ((0, 0), (1, 0))))
            / np.sqrt(1 + rho * rho)
        )
    else:
        raise ValueError(kind)
    return torch.from_numpy(delta.cumsum(1)).float()


def window(close, start=0):
    d = close[:, start : start + 512].diff(dim=1)
    if d.size(1) != 511:
        raise ValueError("wrong history")
    rms = d.square().mean(1, keepdim=True).sqrt()
    if not torch.isfinite(rms).all() or (rms <= 0).any():
        raise ValueError("invalid path")
    return d / rms
