"""Two types of questions. No fitted maps after writing."""

import torch
from torch.nn.functional import normalize
from geometry import flip, contrast


def reverse_path(x):
    return x.flip(1)[:, :, [3, 1, 2, 0]] + x[:, :1, :1] - x[:, -1:, 3:]


def prompts(q, n, temporal):
    past, a, b = q[:, :-n], q[:, -n : -n // 2], q[:, -n // 2 :]
    f = reverse_path if temporal else flip
    # Rebase the second half after a change, preserving the actual seam gap.
    return torch.stack(
        [
            torch.cat([past, i, j + (i[:, -1:, 3:] - a[:, -1:, 3:])], 1)
            for i, j in ((a, b), (a, f(b)), (f(a), b), (f(a), f(b)))
        ],
        1,
    )


def coordinates(q, n, temporal):
    x = q[:, -n:].reshape(len(q), 2, n // 2, 4).mean(-1)
    x = x - x.mean(-1, keepdim=True)
    y = x - x.flip(-1) if temporal else x + x.flip(-1)
    return normalize(y, dim=-1, eps=1.0e-5)


def facts(x, y):
    # Average over every pair of time locations without materializing the tensor product.
    return (x[:, 0] @ y[:, 0].T) * (x[:, 1] @ y[:, 1].T)


def objective(left, right, k, mode):
    if mode == "mismatch":
        k = k.roll(1, 1)
    d = contrast(left)
    pred = d @ right.T

    def norm(t):
        return normalize(t - t.mean(-1, keepdim=True), dim=-1, eps=1.0e-7)

    corr = (norm(pred) * norm(k)).sum(-1)
    return 1 - corr.mean()


def orient(s, q):
    # one unmodified candidate on each side, no per-candidate L2 or thresholds.
    d = contrast(s.double())
    v = (d * q.double()).sum(-1)
    return v.masked_fill(d.norm(dim=-1) < 1.0e-6 * s.double().norm(dim=-1).mean(1), 0)
