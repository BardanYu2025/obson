"""Fixed observations. No search, fitting, or neural execution."""

import numpy as np
from base import norm, ensure

LENGTHS = (1, 2, 4, 8, 16, 32, 64)
TEMP = 0.1


def notes(hl):
    # Touch only odd high and low. Take a difference of adjacent means, all starts.
    ensure(hl.shape[1:] == (256, 2) and (hl > 0).all(), "observations")
    v = np.log(hl / hl[:, :1, :]).mean(2)
    s = np.pad(np.cumsum(v, 1), ((0, 0), (1, 0)))
    all_parts = []
    for h in LENGTHS:
        d = (s[:, 2 * h :] - 2 * s[:, h:-h] + s[:, : -2 * h]) / h
        all_parts.append(norm(d))
    return np.column_stack(all_parts) / np.sqrt(len(all_parts))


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


def votes(logits):
    a = np.exp(logits - logits.max(1, keepdims=True))
    return a / a.sum(1, keepdims=True)


def descent(q, x, p):
    """Negative partial derivative of half squared error w.r.t. softmax logits."""
    mu = np.einsum("bc,bcd->bd", p, x)
    delta = np.einsum("bd,bcd->bc", q - mu, x)
    g = p * (delta - (p * delta).sum(1, keepdims=True))
    return g, 0.5 * np.sum((q - mu) ** 2, 1)


def rowdot(a, b):
    return np.einsum("ij,ij->i", a, b)


def win(g):
    # Uniform on tied maximal gradients.
    top = g >= g.max(1, keepdims=True) - 1e-12
    return top / top.sum(1, keepdims=True)


def response(noteset, half, ids, q, sim):
    p = votes(sim / TEMP)
    gains = {
        k: [] for k in ("live", "ignore", "late", "level", "scramble", "candidate")
    }
    err = []
    for i in range(0, len(q), 128):
        r = slice(i, i + 128)
        for k, y in (("live", noteset), ("level", half[0]), ("late", half[1])):
            xx = y[ids[r]]
            g, loss = descent(y[q[r]], xx, p[r])
            gains[k].append(g)
            if k == "live":
                err.append(loss)
                gains["ignore"].append(descent(np.zeros_like(y[q[r]]), xx, p[r])[0])
                gains["candidate"].append(
                    descent(
                        np.zeros_like(y[q[r]]), xx, np.full_like(p[r], 1 / p.shape[1])
                    )[0]
                )
                gains["scramble"].append(descent(half[2][q[r]], xx, p[r])[0])
    return p, {k: np.vstack(v) for k, v in gains.items()}, np.concatenate(err)


def observations(a):
    hl = a[:, ::2, 1:3]
    y = notes(hl)
    level = norm(np.log(hl / hl[:, :1, :]).mean(2))
    suffix = np.zeros_like(hl)
    suffix[:, :128] = hl[:, 128:129]
    suffix[:, 128:] = hl[:, 128:]
    # A fixed half-time roll of the observation vectors preserves every channel's marginal.
    k = 0
    cut = []
    for h in LENGTHS:
        width = 257 - 2 * h
        cut.append(np.roll(y[:, k : k + width], width // 2, axis=1))
        k += width
    ensure(k == y.shape[1], "width")
    return y, (level, notes(suffix), np.column_stack(cut))
