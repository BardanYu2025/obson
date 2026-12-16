"""Frozen vector search. Labels define examples and scoring, never the distance."""

import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(f):
    return json.loads(f.read_text())


S = read(ROOT / "configs/source.json")
P = read(ROOT / "configs/plan.json")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def labels(c):
    a = c[:, -128:].astype(np.int64)
    up = 2 * a > (a.max(1) + a.min(1))[:, None]
    entries = up[:, 0].astype(int) + (up[:, 1:] & ~up[:, :-1]).sum(1)
    j = np.arange(1, 129)
    longest = (j - np.maximum.accumulate(j * ~up, axis=1)).max(1)

    def tails(v, low, h):
        return (v >= h).astype(int) - (v <= low).astype(int)

    return dict(
        repeated=tails(entries, P["negative_entries"], P["positive_entries"]),
        sustained=tails(longest, P["negative_duration"], P["positive_duration"]),
        order=np.sign(a.argmin(1) - a.argmax(1)),
    )


def norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-10)


def write(q, bins=64):
    # Write just once per full chart. Offsets are in bars and are NOT inputs.
    a = q.astype(np.float64)
    c = a[:, :, 3]
    scale = np.maximum(1.0, c.std(1, keepdims=True))
    z = (c - c.mean(1, keepdims=True)) / scale
    step = np.diff(z, axis=1, prepend=z[:, :1])
    shape = np.stack(
        [
            z,
            abs(step),
            np.abs(a[:, :, 3] - a[:, :, 0]) / scale,
            (a[:, :, 1] - a[:, :, 2]) / scale,
        ],
        -1,
    )
    return shape.reshape(len(a), bins, -1, 4).mean(2).astype("f2")


def read_region(bank, start, local_scale=True):
    if start not in (0, 128, 256, 384):
        raise ValueError("aligned quarters")
    if bank.dtype != np.float16 or bank.shape[1:] != (64, 4):
        raise ValueError("full FP16 bank")
    region = bank[:, start // 8 : start // 8 + 16].astype(float)
    if local_scale:
        c = region[:, :, 0]
        scale = c.std(1)
        # A flat coarse path gives no local scale. Retain its original scale.
        c -= c.mean(1, keepdims=True)
        region /= np.where(scale > 1e-6, scale, 1.0)[:, None, None]
    return region.reshape(len(region), 64)


def fixed(q, start):
    crop = q[:, start : start + 128]
    bank = write(q)
    return dict(
        whole=bank.reshape(len(q), 256),
        slice=read_region(bank, start, False),
        late=read_region(bank, start),
        local8=write(crop, 16).reshape(len(q), 64),
        local2=write(crop, 64).reshape(len(q), 256),
        wrong=read_region(bank, 384 - start),
    )


def similarity(a, b):
    a = a.astype(float)
    b = b.astype(float)
    center = a.mean(0)
    scale = a.std(0, ddof=1)
    scale[scale < 1e-7] = 1
    x = norm((a - center) / scale)
    y = norm((b - center) / scale)
    dot = y @ x.T
    return 0.5 * (dot + dot**2)


def supports(y, rng):
    pools = [np.flatnonzero(y == s) for s in (1, -1)]
    if min(map(len, pools)) < P["per_class"]:
        raise ValueError("few examples")
    return np.array(
        [
            [rng.choice(k, P["per_class"], replace=False) for k in pools]
            for _ in range(P["repeats"])
        ]
    )


def ranks(kernel, draw):
    return np.stack(
        [kernel[:, pos].mean(1) - kernel[:, neg].mean(1) for pos, neg in draw], axis=1
    )


def score(y, z, prod, block):
    # Strictly within-product, within-block AUC. Both directions have equal weight.
    credit = np.zeros((block.max() + 1, z.shape[1]))
    den = np.zeros(len(credit))
    top = []
    for p in np.unique(prod):
        subset = prod == p
        ids = np.flatnonzero(subset)
        if len(ids) < 10:
            raise ValueError("few queries")
        picks = ids[np.argsort(-z[ids], axis=0, kind="stable")[:10]]
        top.append((y[picks] == 1).mean(0))
        for t in np.unique(block[subset]):
            m = subset & (block == t)
            pos = z[m & (y == 1)]
            neg = z[m & (y == -1)]
            if len(pos) * len(neg) == 0:
                continue
            credit[t] += 0.5 + 0.5 * np.sign(pos[:, None, :] - neg[None, :, :]).mean(
                (0, 1)
            )
            den[t] += 1
    return credit, den, np.stack(top).mean(0)
