"""Serializable per-window price coordinates plus composable attention.
No questions, reference prices or target addresses are inputs at write time."""

from functools import lru_cache
import numpy as np
import torch
from .readout import rows


@lru_cache(maxsize=512)
def layout(n):
    """IDs 0..n-2 are internal nodes, n-1..2*n-2 are time-ordered leaves."""
    assert 1 <= n <= 512
    nodes = [None] * (2 * n - 1)
    nxt = 0

    def visit(a, b):
        nonlocal nxt
        if b - a == 1:
            i = n - 1 + a
            nodes[i] = (a, b, None, None)
        else:
            i = nxt
            nxt += 1
            mid = (a + b) // 2
            nodes[i] = (a, b, visit(a, mid), visit(mid, b))
        return i

    root = visit(0, n)
    assert root == 0 and nxt == n - 1
    return tuple(nodes)


def cover(n, a, b):
    assert 0 <= a < b <= n
    tree = layout(n)

    def visit(i):
        lo, hi, left, right = tree[i]
        if lo >= b or hi <= a:
            return []
        if lo >= a and hi <= b:
            return [i]
        return visit(left) + visit(right)

    return visit(0)


def compress(z, w):
    p = (rows(z).double() @ w["basis"][:, :4]).float()
    return torch.cat((z[:, :8], p.flatten(1)), 1).numpy().copy()


def matrices(w):
    lift = w["basis"][:, :4].T @ w["d"][:8].double()
    return tuple(v.numpy().astype("f8") for v in [lift, w["d"][8], w["first"]])


def legal(v):
    o, h, left, c = np.moveaxis(v, -1, 0)
    return np.stack(
        [o, np.maximum(h, np.maximum(o, c)), np.minimum(left, np.minimum(o, c)), c], -1
    )


def first(x, w):
    y = x.astype("f8") @ w[2][:-1] + w[2][-1]
    return legal(np.concatenate([np.zeros_like(y[..., :1]), y], -1))


def other(x, w):
    return legal(x.astype("f8") @ w[0] + w[1])


def prices(z, w):
    n = int(z[0, 0])
    assert np.all(z[:, 0] == n) and 1 <= n <= 512
    return np.concatenate(
        [
            first(z[:, 3:8], w)[:, None, :],
            other(z[:, 8 : 4 * n + 4].reshape(len(z), n - 1, 4), w),
        ],
        1,
    )


def combine(v, u, hard):
    if hard:
        return np.concatenate(
            [np.maximum(v[:, :2], u[:, :2]), np.zeros_like(u[:, 2:])], 1
        )
    logz = np.logaddexp(v[:, 2:], u[:, 2:])
    mean = np.exp(v[:, 2:] - logz) * v[:, :2] + np.exp(u[:, 2:] - logz) * u[:, :2]
    return np.concatenate([mean, logz], 1)


def write(p, w, key, hard=False):
    x = prices(p, w)
    n = x.shape[1]
    assert p.shape == (len(x), 4 * n + 4) and key.shape == (4, 2)
    nodes = layout(n)
    v = np.empty((len(x), 2 * n - 1, 4), "f8")
    v[:, n - 1 :, :2] = x[:, :, [1, 2]] * [1.0, -1.0]
    v[:, n - 1 :, 2:] = x @ key
    for i in range(n - 2, -1, -1):
        left, r = nodes[i][2:]
        v[:, i] = combine(v[:, left], v[:, r], hard)
    z = np.zeros((len(x), 4096), "f4")
    z[:, : 4 * n + 4] = p
    z[:, 4 * n + 4 : 8 * n] = v[:, : n - 1].reshape(len(x), 4 * (n - 1))
    assert np.isfinite(z).all()
    return np.frombuffer(z.tobytes(), np.float32).reshape(z.shape).copy()


class Reader:
    """Counts distinct FP32 fields logically required per query, no input cache."""

    def __init__(self, z, w, key, mode):
        assert z.shape == (4096,) and z.dtype == np.float32
        assert mode in ("mass", "mean", "hard")
        self.n = int(z[0])
        assert z[0] == self.n and z[1] > 0 and z[2] > 0
        self.nodes = layout(self.n)
        self.mode = mode
        self.z, self.w, self.key = z, w, key
        self.used = 3
        self.memo = {}

    def fetch(self, i):
        if i in self.memo:
            return self.memo[i]
        n = self.n
        if i < n - 1:
            base = 4 * n + 4 + i * 4
            # For mass routing, only the last two cells are needed.
            j = base + (2 if self.mode == "mass" else 0)
            t = self.z[j : j + 2]
            self.used += 2
        else:
            j = i - (n - 1)
            if j == 0:
                p = first(self.z[3:8], self.w)
                self.used += 5
            else:
                p = other(self.z[4 * j + 4 : 4 * j + 8], self.w)
                self.used += 4
            t = p @ self.key if self.mode == "mass" else (p[1], -p[2])
        self.memo[i] = tuple(map(float, t))
        return self.memo[i]

    def locate(self, a, b):
        ids = cover(self.n, a, b)

        def best(nodes, k):
            return max(nodes, key=lambda i: self.fetch(i)[k])

        pos = []
        for k in [0, 1]:
            i = best(ids, k)
            while i < self.n - 1:
                i = best(self.nodes[i][2:], k)
            pos.append(self.nodes[i][0] - a)
        return pos

    def touch(self, a, b, thresholds):
        assert self.mode != "mass"
        ids = cover(self.n, a, b)
        pos = []
        for k, val in enumerate(thresholds):
            i = next((i for i in ids if self.fetch(i)[k] >= val), None)
            if i is None:
                pos.append(-1)
                continue
            while i < self.n - 1:
                left, r = self.nodes[i][2:]
                i = left if self.fetch(left)[k] >= val else r
            pos.append(self.nodes[i][0] - a if self.fetch(i)[k] >= val else -1)
        return pos
