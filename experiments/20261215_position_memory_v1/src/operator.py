"""Two time scales per observable, derived without price observations."""

import numpy as np
import json
from pathlib import Path

LAGS = (2, 4, 6, 8, 10, 12, 14, 16, 20, 24)
GRID = np.arange(1, 25)
K = (GRID[None, :] <= np.array(LAGS)[:, None]).astype("f8")
V = np.linalg.svd(K, full_matrices=False)[2][:2].copy()
# Resolve arbitrary signs before storing a coordinate system.
V *= np.sign(V[:, :1])
D = np.stack([np.ones(len(LAGS)), np.log(np.asarray(LAGS) / 8)], axis=1)
A = np.linalg.solve(D.T @ D, D.T)
basis = json.loads((Path(__file__).resolve().parents[1] / "configs/bases.json").read_text())
if not np.allclose(V, basis["V"], rtol=0, atol=1e-10) or not np.allclose(
    A, basis["A"], rtol=0, atol=1e-10
):
    raise ValueError("Different lag geometry")
V, A = np.asarray(basis["V"]), np.asarray(basis["A"])


def write(order, amplitude):
    signed = np.arcsinh((order @ V.T) / 5)
    size = np.log1p(np.maximum.accumulate(amplitude, axis=-1)[..., np.array(LAGS) - 1]) @ A.T
    return np.concatenate([signed, size], axis=2).reshape(len(order), 256).astype("<f2")


def interval(x):
    o, h, low, c = x.transpose(2, 0, 1)
    fields = np.stack(
        [
            h - np.maximum(o, c),
            np.maximum(o - c, 0),
            np.minimum(o, c) - low,
            np.maximum(c - o, 0),
        ],
        axis=2,
    ).clip(min=0)
    signed = []
    sizes = []
    for k in GRID:
        v = np.zeros((len(o), 512, 2))
        v[:, k:] = fields[:, :-k, ::2] * fields[:, k:, 1::2] - fields[:, :-k, 1::2] * fields[:, k:, ::2]
        signed.append(v.reshape(len(o), 32, 16, 2).sum(2))
        v[:, k:] = np.stack([h[:, :-k] - low[:, k:], h[:, k:] - low[:, :-k]], 2).clip(min=0)
        sizes.append(v.reshape(len(o), 32, 16, 2).max(2))
    return write(np.stack(signed, -1), np.stack(sizes, -1))


def read(z, s, e, k_order, k_amp):
    if z.ndim != 2 or z.shape[1] != 256 or z.dtype != np.float16:
        raise ValueError("Need FP16 storage")
    m = z.astype("f8").reshape(-1, 32, 4, 2)
    start = np.arange(0, 512, 16)
    weight = np.maximum(0, np.minimum(e, start + 16) - np.maximum(s, start)) / 16
    a = V @ (GRID <= k_order)
    signed = np.sinh(m[:, :, :2]) * 5 @ a
    size = np.expm1(m[:, :, 2:] @ np.array([1, np.log(k_amp / 8)])).clip(min=0)
    return (signed * weight[None, :, None]).sum(1), size[:, weight > 0].max(1)
