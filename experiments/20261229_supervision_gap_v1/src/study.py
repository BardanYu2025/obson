"""Exact subclass of the two orthogonal layers, adapted on generated inputs only."""

import hashlib
import numpy as np
import torch
from torch.nn.functional import normalize
from cases import BATCH, D, K
from writer import Axis, transform, reverse, chart, inv, standardize


def digest(x):
    return hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()


def init(seed):
    a = Axis(K, seed)
    a.initialize()
    return a


def basis(x, seed):
    # R=I-2PP^T takes E=[e_1...e_K] into an orthonormal basis for
    # a random sketch of the TRAINING covariance range. No teacher or task used.
    mean, rms = standardize(x)
    rng = torch.Generator().manual_seed(seed + 10309)
    y = (x.double() - mean) / rms
    U = torch.linalg.qr(y.T @ torch.randn(len(y), K, generator=rng, dtype=y.dtype)).Q
    a, _, b = torch.linalg.svd(U[:K])
    W = U @ (a @ b).T
    v = W.clone()
    v[:K] -= torch.eye(K)
    p = torch.linalg.qr(v).Q
    torch.testing.assert_close(W, reflect(torch.eye(K, D, dtype=y.dtype), p).T)
    return mean, rms, p


def reflect(t, p):
    return t - 2 * ((t @ p) @ p.T)


def coords(x, params):
    mu, rms, p = params
    return reflect((x.double() - mu) / rms, p)


def saved(x, params, mats):
    t = coords(x, params)
    z = transform(t[..., :K], mats)
    return torch.cat((z, chart(chart(t[..., K:]))), -1).float()


def restore(z, params, mats):
    mu, rms, p = params
    t = torch.cat(
        [reverse(z[..., :K].double(), mats), inv(inv(z[..., K:].double()))], -1
    )
    return (reflect(t, p) * rms + mu).float()


def mix(x):
    a, b, c, d = x.unbind(-2)
    return ((a - b) - (c - d)) / 4


def norm(t):
    return normalize(t - t.mean(-1, keepdim=True), dim=-1, eps=1e-7)


def order(seed, size, epochs):
    assert size % (6 * BATCH) == 0
    rng = np.random.default_rng(seed + 11977)
    grid = rng.permutation(size).reshape(-1, 6)
    rows = []
    for e in range(epochs):
        if e % 6 == 0:
            perm = rng.random(grid.shape).argsort(1)
        pos = (np.arange(6)[None, :] + perm[:, e % 6, None]) % 6
        cols = np.take_along_axis(grid, pos, axis=1).T
        rows.append(
            np.stack([rng.permutation(col) for col in cols])
            .reshape(3, 2, -1, BATCH)
            .transpose(2, 0, 1, 3)
        )
    ans = np.array(rows)
    assert (np.sort(ans.reshape(epochs, -1), axis=1) == np.arange(size)).all()
    assert all(
        np.all(np.bincount(ans[:, :, j, k].reshape(-1)) == epochs // 6)
        for j in range(3)
        for k in range(2)
    )
    return torch.tensor(ans)
