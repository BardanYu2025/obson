"""Fixed observations. No search, fitting, or neural execution."""

import numpy as np
from base import ensure


def witness(oc):
    """Independent addresses, beginning with bar 2. No access to any odd bar."""
    ensure(oc.shape[1:] == (256, 2) and (oc > 0).all(), "witness")
    parts = []
    for k in (4, 16, 64):
        v = np.sign(oc[:, k - 1 :: k, 1] - oc[:, ::k, 0])
        parts.append((v - v.mean(1, keepdims=True)) / np.sqrt(6 * v.shape[1]))
    # Of the next 32 even closes, how many are above/below the prior range?
    c = oc[:, :, 1].reshape(-1, 8, 32)
    hi, lo = c[:, :-1].max(-1, keepdims=True), c[:, :-1].min(-1, keepdims=True)
    b = (c[:, 1:] > hi).mean(2) - (c[:, 1:] < lo).mean(2)
    return dict(
        order=np.column_stack(parts),
        background=(b - b.mean(1, keepdims=True)) / np.sqrt(14),
    )


def original(x):
    out = []
    for h in (8, 32, 128):
        v = np.sign(x[:, h - 1 :: h, 3] - x[:, ::h, 0])
        out.append((v - v.mean(1, keepdims=True)) / np.sqrt(6 * v.shape[1]))
    a = x.reshape(-1, 64, 8, 4)[:, :, 1:7, 3]
    d = np.sign(np.diff(a, axis=2))
    turns = np.where(d[:, :, 1:] * d[:, :, :-1] < 0, d[:, :, :-1], 0)
    return dict(
        legacy=np.column_stack(out),
        turns=(turns - turns.mean(1, keepdims=True)).reshape(len(x), -1) / np.sqrt(512),
    )


def rowdot(a, b):
    return np.einsum("ij,ij->i", a, b)
