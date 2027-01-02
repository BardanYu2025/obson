"""Necessary rank of a noise-free, affine autonomous realisation, oracle basis per slice."""

import numpy as np
from synthetic import features, K
from base import ensure

WIDTH = 64


def bound(x):
    n = len(x)
    ensure(x.shape == (n, WIDTH, 4) and (x > 0).all(), "rank panel")
    x = x.astype(float)
    # delay-ordered columns; remove all constant offsets by centering over time
    pairs = np.arange(WIDTH - K + 1)[:, None] + np.arange(K)
    a = features(x)[:, pairs].reshape(n, WIDTH - K + 1, 4 * K)
    a -= a.mean(1, keepdims=True)
    sv = np.linalg.svd(a, compute_uv=False)
    tol = np.expm1(0.5 / 10000.0)
    limit = 10.0 * tol**2 * np.sum(x[:, :, 1][:, pairs] ** 2, axis=(1, 2))
    residual = np.cumsum(sv[:, ::-1] ** 2, axis=1)[:, ::-1]
    # A one part per million guard on the relaxed squared-error budget.
    ratio = residual / limit[:, None]
    return (ratio > 1.000001).sum(1), ratio[:, 12]


def oracle_rank(rows):
    need = []
    ratio = []
    used = set()
    for first in range(0, len(rows), 256):
        batch = rows[first : first + 256]
        a = np.stack([u for p, c, i, u in batch])
        i = np.arange(512)
        reset = np.column_stack(
            (np.ones(len(batch), bool), np.diff(a[:, :, 0], axis=1) != 1)
        )
        age = i - np.maximum.accumulate(np.where(reset, i, 0), axis=1)
        win, idx = np.nonzero(age % WIDTH == WIDTH - 1)
        if not len(idx):
            continue
        used.update((first + win).tolist())
        segment = a[win[:, None], idx[:, None] - WIDTH + 1 + np.arange(WIDTH), 1:]
        r, m = bound(segment)
        need.append(r)
        ratio.append(m)
    r = np.concatenate(need)
    m = np.concatenate(ratio)
    ensure(np.array_equal(r > 12, m > 1.000001), "bound")
    return dict(
        windows=len(used),
        slices=len(r),
        ruled_out=int(np.sum(r > 12)),
        minimum_rank_counts=np.bincount(r, minlength=4 * K + 1).tolist(),
        quantiles=np.quantile(r, [0.1, 0.5, 0.9]).tolist(),
        ratio_quantiles=np.quantile(m, [0.1, 0.5, 0.9]).tolist(),
    )
