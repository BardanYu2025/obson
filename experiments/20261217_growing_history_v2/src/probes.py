"""Only a byte-roundtripped state and position are available to the probes."""

import torch
import numpy as np
from .stream import pair

AT = np.array([159, 223, 287, 351, 415])
TIMES = np.array([0, 1, 2, 15, 16, 31, 32, 33, 47, 48, 63, 64])
ADJ = np.where(np.diff(TIMES) == 1)[0]
INTERIOR = ADJ[ADJ != 0]


def observations(seed, n):
    x, _b, _s = pair(np.random.default_rng(seed), n, True, length=576)
    return torch.tensor(x, dtype=torch.float32)


def window(x, j, layout):
    start = j if layout == "fixed" or j == 0 else 64
    # Omit all not-yet-closed bars; pad only inside the encoder.
    w = x[:, start : 512 + j].clone()
    w[:, 0, 0] = 0
    offset = start if layout == "left" else j
    return w, AT - offset


def event(a, b):
    return np.where(a * b < 0, np.sign(a), 0).astype("i1")


def fact(x):
    a = x.numpy()
    r = a[..., 0] + a[..., 1]
    v = abs(a[..., 1]) + a[..., 2] + a[..., 3]
    return r, v


def ask(r, v, i):
    s = r.cumsum(-1)
    u = v.cumsum(-1)
    return dict(
        turn=event(r[:, i], r[:, i + 1]),
        move=np.sign(s[:, i] - s[:, i - 31]).astype("i1"),
        size=np.sign(
            u[:, i[1]] - u[:, i[1] - 47] - u[:, i[3]] + u[:, i[3] - 47]
        ).astype("i1"),
        impulse=r[:, i] - r[:, i + 1],
    )


def challenge(x):
    # Two histories differ only in the order of a pulse. The cumulative change after it is identical.
    pos = AT[np.arange(len(x)) % len(AT)]
    amp = 2 * np.sqrt(np.mean(fact(x[:, 64:513])[0] ** 2, 1))
    z = x.numpy().copy()
    rows = np.arange(len(x))
    for k in (0, 1):
        z[rows, pos + k, 0] = 0
        z[rows, pos + k, 1] = amp * (1 - 2 * k)
    neg = z.copy()
    for k in (0, 1):
        neg[rows, pos + k, 1] *= -1
    return torch.from_numpy(np.concatenate([z, neg]))


def fixed48(x, j, layout):
    w, ix = window(x, j, layout)
    r, v = fact(w)
    # Fixed projection preserved as a reference of matched length. 96 scalars overall.
    h = w.size(1)
    q = np.cos(np.pi * (np.arange(h) + 0.5)[:, None] * np.arange(48) / h) * np.sqrt(
        2 / h
    )
    q[:, 0] /= 2**0.5
    # This projection sees unpadded bars. Remove the grid offset, never the age of the query.
    offset = 512 - h if layout == "right" else 0
    return ask(r @ q @ q.T, v @ q @ q.T, ix - offset)


def reference(x):
    truth = ask(*fact(x), AT)
    out = {k: truth[k] for k in ("turn", "move", "size")}
    for align in ("fixed", "left", "right"):
        preds = [fixed48(x, j, align) for j in TIMES]
        for key in out.copy():
            if key in ("turn", "move", "size"):
                out[align + "_" + key] = np.stack([a[key] for a in preds], 1)
    return out


def count(y, p, intervals):
    intervals = np.asarray(intervals)
    a = p[:, intervals]
    b = p[:, intervals + 1]
    t = np.broadcast_to(y[:, None, :], a.shape)

    def total(v):
        return v.sum((1, 2))

    return np.stack(
        [
            np.stack(
                [
                    total(t == c),
                    total((a == c) | (b == c)),
                    total((a == c) & (b == c) & (t == c)),
                ],
                1,
            )
            for c in (1, -1)
        ],
        1,
    )


def f1(count):
    truth, claim, both = np.moveaxis(count, -1, 0)
    return np.mean(2 * both / np.maximum(truth + claim, 1), -1)


def stats(ref, table, k):
    pred = table[k + "_turn"]
    y = ref["turn"]

    def value(t):
        return float(f1(count(y, pred, t).sum(0)))

    out = dict(
        interior=value(INTERIOR),
        reset=value([0]),
        flipped=float((pred[:, INTERIOR] != pred[:, INTERIOR + 1]).mean()),
        wrong=float(f1(count(np.roll(y, 1, axis=0), pred, INTERIOR).sum(0))),
        events=count(y, pred, INTERIOR).sum(0).tolist(),
    )
    for key in ("size", "move"):
        out[key] = float((table[k + "_" + key] == ref[key][:, None]).mean())
    if k + "_response" in table:
        c = table[k + "_cf"]
        out["counterfactual"] = float(
            np.all(c == np.array([1, -1]), axis=(1, 2)).mean()
        )
        out["response"] = float(np.median(table[k + "_response"]))
        out["single_cf"] = float((c == np.array([1, -1])).mean())
    return out
