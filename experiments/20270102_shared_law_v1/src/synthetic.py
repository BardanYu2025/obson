"""Blind identification from synthetic OHLC. No price sequence is fitted here."""

from typing import NamedTuple
import numpy as np
from base import ensure

K = 8
N = 512


def features(x):
    o, h, low, c = x.transpose(2, 0, 1)
    return np.stack([o, c, h - np.maximum(o, c), np.minimum(o, c) - low], -1)


def prices(y):
    o, c, w, v = y.transpose(2, 0, 1)
    return np.stack([o, np.maximum(o, c) + w, np.minimum(o, c) - v, c], -1)


class Rule(NamedTuple):
    mean: np.ndarray
    basis: np.ndarray
    step: np.ndarray
    read: np.ndarray


def identify(x):
    # Only visible training windows. Amount of information in the seed chosen by rank.
    y = features(x)
    mean = y.mean(axis=(0, 1))
    d = y - mean
    p = d[:, :K].reshape(len(y), -1)
    f = d[:, 1 : K + 1].reshape(len(y), -1)
    _, s, vt = np.linalg.svd(p, full_matrices=False)
    r = int(np.sum(s > s[0] * 1.0e-10))
    basis = vt[:r].T
    u = p @ basis
    step = np.linalg.lstsq(u, f @ basis, rcond=None)[0]
    return Rule(mean, basis, step, basis[:4].T)


def encode(prefix, r):
    ensure(prefix.shape[1:] == (K, 4), "prefix only")
    return ((features(prefix) - r.mean).reshape(len(prefix), -1) @ r.basis).astype(
        "<f4"
    )


def autonomous(z, r):
    h = z.astype(float)
    y = []
    for _ in range(N):
        y.append(h @ r.read + r.mean)
        h = h @ r.step
    return prices(np.stack(y, axis=1))


def world(seed):
    rng = np.random.default_rng(seed)
    d = 12
    a = np.zeros((d, d))
    for j, phi in enumerate(np.linspace(0.19, 2.85, d // 2)):
        c, s = np.cos(phi), np.sin(phi)
        a[2 * j : 2 * j + 2, 2 * j : 2 * j + 2] = [[c, -s], [s, c]]
    rotation = np.linalg.qr(rng.normal(size=(d, d)))[0]
    a = rotation.T @ a @ rotation
    c = np.linalg.qr(rng.normal(size=(d, 4)))[0]
    s = rng.normal(size=(160, d))
    s /= np.linalg.norm(s, axis=1, keepdims=True)
    h = np.concatenate((s[:96], -s[:96], s[96:]))
    y = []
    for _ in range(N):
        y.append(h @ c + [100.0, 100.0, 2.0, 2.0])
        h = h @ a
    x = prices(np.stack(y, axis=1))
    return x[:192], x[192:], a


def blind(seed):
    train, eval_x, true_step = world(seed)
    r = identify(train)
    z = encode(eval_x[:, :K], r)
    x = autonomous(z, r)
    err = np.abs(x - eval_x)
    alt = eval_x.copy()
    alt[:, 199, 1] += 7.0
    z1 = encode(alt[:, :K], r)
    ensure(np.array_equal(z, z1), "unseen spike changed seed")
    # Stick to the two known physical alternatives, random choice never exposed.
    alt_err = np.abs(x[:, 199, 1] - alt[:, 199, 1])
    true = np.sort(np.angle(np.linalg.eigvals(true_step)))
    est = np.sort(np.angle(np.linalg.eigvals(r.step)))
    ensure(true.size == est.size, "rank")
    drift = np.max(np.abs(true - est))
    ensure(
        err.max() < 1.0e-5 and alt_err.min() > 6.9999 and drift < 1.0e-9, "blind law"
    )
    shifted = encode(eval_x[:, K : 2 * K], r)
    consistency = np.max(
        np.abs(z.astype(float) @ np.linalg.matrix_power(r.step, K) - shifted)
    )
    return dict(
        train=len(train),
        held=len(z),
        rank=z.shape[1],
        seed_bytes=z[0].nbytes,
        rule_bytes=sum(v.nbytes for v in r),
        phase_error=float(drift),
        prefix_max=float(err[:, :K].max()),
        unseen_max=float(err[:, K:].max()),
        adjacent_state_error=float(consistency),
        spike_min_error=float(alt_err.min()),
        shifted_seed_same=bool(np.array_equal(z, z1)),
        two_way_bound=3.5,
    )


def information():
    # Y may be shared by both views, composed of two parts, or their exclusive-or.
    # Compute all four conditional entropies from the population support.
    def bits(items):
        n = len(items)
        return float(sum(np.log2(n / items.count(y)) for y in items) / n)

    out = {}
    for mode in ("redundant", "disjoint", "joint", "noise"):
        rows = []
        for a in range(2):
            for b in range(2):
                for c in range(2):
                    d = a if mode == "redundant" else b
                    y = dict(redundant=a, disjoint=2 * a + d, joint=a ^ d, noise=c)[
                        mode
                    ]
                    rows.append((a, d, y))
        v = []
        for inds in ((), (0,), (1,), (0, 1)):
            side = [tuple(row[i] for i in inds) for row in rows]
            v.append(bits([(s, row[2]) for s, row in zip(side, rows)]) - bits(side))
        out[mode] = dict(bits=v, gamma=v[1] + v[2] - v[0] - v[3])
    return out
