"""Normalized price amplitudes from the previous candidate-only test."""

import numpy as np
from base import ensure


def layout():
    rng = np.random.default_rng(21101)
    return [list(map(int, rng.permutation([128, 32, 8]))) for _ in range(3)]


def view(a, widths):
    ensure(sum(widths) == a.shape[1] == 168, "view")
    x = np.log(a / a[:, :1, :1])
    # Independently normalize AN ENTIRE VISIBLE SIDE. No gap crosses a side.
    s = (
        np.sum(x[:, :, 1] - x[:, :, 2], axis=1)
        + np.abs(x[:, 1:, 0] - x[:, :-1, 3]).sum(1)
    ) / 168
    scaled = x / np.where(s > 0, s, 1)[:, None, None]
    paths = []
    steps = []
    j = 0
    for w in widths:
        group = scaled[:, j : j + w]
        paths.append(group[:, :, 3:4] - group[:, :1, :1])
        steps.append(np.diff(group, axis=1))
        j += w
    return [paths, steps], x.reshape(len(a), -1), s > 0
