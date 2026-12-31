"""Temporal evidence about a candidate level. No network or price decoder here."""

import numpy as np


def tables(c, stride=1):
    # anchors [n/4,3n/4), changes before and after anchor; O(B n^2)
    n = c.shape[1]
    i = np.arange(n // 4, 3 * n // 4, stride)
    side = np.sign(c[:, None, :] - c[:, i, None]).astype(np.int8) + 1
    # Pool every valid directed edge; shorter scales have more samples.
    count = np.zeros((len(c), len(i), 2, 9))
    lag = 1
    while lag < n // 8:
        j = np.arange(n - lag)
        valid = np.stack((j + lag < i[:, None], j > i[:, None]), 1)
        pairs = 3 * side[..., :-lag] + side[..., lag:]
        # encode (batch,anchor,side,bin) without inspecting prediction scores
        for a in range(len(i)):
            for k in (0, 1):
                t = (
                    pairs[:, a][:, valid[a, k]].astype(np.int64)
                    + 9 * np.arange(len(c))[:, None]
                )
                count[:, a, k] += np.bincount(t.ravel(), minlength=9 * len(c)).reshape(
                    len(c), 9
                )
        lag *= 2
    return count / count.sum(-1, keepdims=True)


def roles(p):
    # [prices below, ties, prices above]; 0->2 and 2->0 are strict crossings.
    mat = p.reshape(*p.shape[:-1], 3, 3)
    occ = 0.5 * (mat.sum(-1) + mat.sum(-2))
    diff = occ[..., 2] - occ[..., 0]
    return np.stack(
        [0.5 * np.abs(diff[..., 1] - diff[..., 0]), (p[..., 2] + p[..., 6]).mean(-1)], 1
    )


def unseen(x, stride=1):
    # No adjacent pair or close-vs-close label. Midpoints relative to candidate close.
    n = x.shape[1]
    i = np.arange(n // 4, 3 * n // 4, stride)
    side = np.sign((x[:, :, 1] + x[:, :, 2])[:, None, :] - 2 * x[:, i, 3, None])
    m = np.arange(n)

    def project(b, mask):
        return np.einsum("bmt,mt->bm", b.astype("f8"), mask) / mask.sum(-1)

    diff = project(side, m > i[:, None]) - project(side, m < i[:, None])
    lag = n // 8
    crossed = side[..., lag:] * side[..., :-lag] < 0
    a = project(crossed, m[lag:] < i[:, None])
    b = project(crossed, m[:-lag] > i[:, None])
    return np.stack([0.5 * np.abs(diff), 0.5 * (a + b)], 1)


def pick(value):
    value = np.round(np.asarray(value, dtype="f8"), 10)
    cutoff = np.partition(value, -2, axis=-1)[..., -2:-1]
    first = value > cutoff
    eq = value == cutoff
    return first + eq * ((2 - first.sum(-1, keepdims=True)) / eq.sum(-1, keepdims=True))


def select(scores, target):
    p = pick(scores)
    return np.concatenate([(p * target).sum(-1), (p[:, ::-1] * target).sum(-1)], 1)


def local(x):
    # Incidental normalization is immaterial for these chart-relative rankings.
    uc = x.shape[1] // 4
    width = x[:, uc:-uc, 1] - x[:, uc:-uc, 2]
    return np.stack([width, width], 1)
