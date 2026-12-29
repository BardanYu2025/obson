"""Two types of questions. No fitted maps after writing."""

import torch
from geometry import flip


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
