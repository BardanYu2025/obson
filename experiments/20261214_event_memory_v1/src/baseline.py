"""Deterministic price-only 768-number transform. No optimisation or fitted price parameters."""

import numpy as np


def dct_fields(fields):
    n = 8
    k = np.arange(3)
    basis = np.cos(np.pi * (np.arange(n)[:, None] + 0.5) * k / n) * np.sqrt(2 / n)
    basis[:, 0] /= np.sqrt(2)
    window = fields.reshape(-1, 64, n, 4)
    code = np.einsum("bgif,ik->bgkf", window, basis).astype(np.float32)
    approximation = np.einsum("bgkf,ik->bgif", code, basis).reshape(-1, 512, 4)
    approximation[:, :, 2:] = np.maximum(0.0, approximation[:, :, 2:])
    approximation[:, 0, 0] = approximation[:, 0, 1]
    return code, approximation
