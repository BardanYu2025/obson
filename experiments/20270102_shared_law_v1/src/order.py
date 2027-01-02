"""Blind chronological order of whole price fragments. Integer arithmetic only for the codec."""

import numpy as np
from base import ensure

M = 1 << 12
L = 1 << 30
PRIOR = 16
SCALES = (1, 4, 16)
ARMS = (
    "fair",
    "pair",
    "activity",
    "base",
    "A",
    "D",
    "magnitudes",
    "pooled",
    "separate",
    "joint",
    "swap",
)


# Each column of data: candidate only, activity only, local history,
# A sign, D sign, A amplitude relative to G, D amplitude relative to G.
def trit(x):
    return np.sign(x) + 1


def packed(block):
    dy = block[..., 3].sum(axis=-1)
    activity = (np.maximum(0, block[..., 1]) - np.minimum(0, block[..., 2])).sum(
        axis=-1
    )
    return trit(dy), activity


def visible(frame):
    # Inputs are A,D,G, then the two canonical candidates. No original ordering.
    s, v = packed(frame)
    pair = 3 * (3 * s[:, 3] + s[:, 4]) + trit(v[:, 3] - v[:, 4])
    act = pair * 3 + trit(2 * v[:, 2] - v[:, 3] - v[:, 4])
    b = act * 9 + 3 * s[:, 2] + trit(frame[:, 2, -1, 3])
    return np.stack(
        [
            pair,
            act,
            b,
            s[:, 0],
            s[:, 1],
            trit(v[:, 0] - v[:, 2]),
            trit(v[:, 1] - v[:, 2]),
        ],
        axis=1,
    ).astype(np.int32)


def normalize(y):
    # Lexicographic sort in exact integer price coordinates relative to preceding closes.
    a, b = y[:, 3].reshape(len(y), -1), y[:, 4].reshape(len(y), -1)
    j = (a != b).argmax(1)
    idx = np.arange(len(y))
    bit = a[idx, j] > b[idx, j]
    tied = a[idx, j] == b[idx, j]
    return restore(y, bit), bit, tied


def restore(y, bit):
    z = y.copy()
    z[bit, 3:] = z[bit, 3:][:, ::-1]
    return z


def level(y, prior):
    z = y.reshape(len(y), -1, 4)
    prev = np.cumsum(z[:, :, 3], axis=1) - z[:, :, 3] + prior[:, None]
    return z + prev[:, :, None]


def cut(x, t, width):
    w = 5 * width
    i = np.arange(x.shape[1])
    reset = np.column_stack((np.ones(len(x), bool), np.diff(t, axis=1) != 1))
    age = i - np.maximum.accumulate(np.where(reset, i, 0), axis=1)
    row, end = np.nonzero((age >= w) & (age % w == 0))
    if len(row) == 0:
        return None
    idx = end[:, None] + np.arange(1 - w, 1)
    current = x[row[:, None], idx]
    prev = x[row[:, None], idx - 1, 3]
    y = (current - prev[:, :, None]).reshape(len(row), 5, width, 4)
    z, bit, tied = normalize(y)
    cand = visible(z)
    # Both counterfactuals must admit positive OHLC. Reordering only translates bars.
    original = level(restore(z, bit), prev[:, 0])
    ensure(np.array_equal(original, current), "physical round trip")
    reverse = level(restore(z, ~bit), prev[:, 0])
    ensure((original[:, -1, 3] == reverse[:, -1, 3]).all(), "endpoints")
    bad = (reverse[:, :, 2] <= 0).any(axis=1)
    keep = ~(bad | tied)
    # Independent order bit deletion. Sorting the counterfactual must be identical.
    check, flip, _ = normalize(restore(y, np.ones(len(y), bool)))
    ensure(
        np.array_equal(z, check) and np.all(bit[keep] != flip[keep]), "canonical leak"
    )
    return row[keep], cand[keep], bit[keep], np.array([len(row), tied.sum(), bad.sum()])


def address(u):
    p, v, b, a, d, va, vd = u.T
    return dict(
        fair=np.zeros_like(p),
        pair=p,
        activity=v,
        base=b,
        A=3 * b + a,
        D=3 * b + d,
        magnitudes=9 * b + va * 3 + vd,
        pooled=b * 9 + np.minimum(a, d) * 3 + np.maximum(a, d),
        separate=b * 9 + a * 3 + d,
        joint=b * 9 + a * 3 + d,
        swap=b * 9 + d * 3 + a,
    )


def laws(u, y):
    addr = address(u)

    def branch(name, parent, fan):
        k = len(parent) * fan
        ones = np.bincount(addr[name][y], minlength=k)
        alln = np.bincount(addr[name], minlength=k)
        return (ones + PRIOR * np.repeat(parent, fan)) / (alln + PRIOR)

    fair = np.array([0.5])
    pair = branch("pair", fair, 27)
    act = branch("activity", pair, 3)
    b = branch("base", act, 9)
    a = branch("A", b, 3)
    d = branch("D", b, 3)
    m = branch("magnitudes", b, 9)
    both = branch("joint", b, 9)
    pool = branch("pooled", b, 9)

    # Odds product divided by common prior odds, no double counting.
    def odds(p):
        return p / (1 - p)

    r = odds(a.reshape(-1, 3, 1)) * odds(d.reshape(-1, 1, 3)) / odds(b[:, None, None])
    sep = (r / (1 + r)).reshape(-1)
    out = dict(
        fair=fair,
        pair=pair,
        activity=act,
        base=b,
        A=a,
        D=d,
        magnitudes=m,
        pooled=pool,
        separate=sep,
        joint=both,
        swap=both,
    )
    return {k: np.clip(np.rint(p * M), 1, M - 1).astype("<u2") for k, p in out.items()}


def code(y, probs):
    """One stream for the disjoint binary questions. Variable lengths, no per-record padding."""
    s = L
    buf = bytearray()
    for bit, p in zip(y[::-1].tolist(), probs[::-1].tolist(), strict=True):
        f = p if bit else M - p
        c = M - p if bit else 0
        if s >= (L // M) * 65536 * f:
            buf.extend((s & 65535).to_bytes(2, "little"))
            s >>= 16
        s = (s // f) * M + s % f + c
    buf.extend(s.to_bytes(8, "little"))
    return bytes(buf)


def decode(buf, probs):
    s = int.from_bytes(buf[-8:], "little")
    pos = len(buf) - 8
    ensure(L <= s < L * 65536 and pos >= 0 and pos % 2 == 0, "frame")
    out = bytearray()
    for p in probs.tolist():
        x = s % M
        bit = x >= M - p
        out.append(bit)
        f = p if bit else M - p
        s = (s // M) * f + x - (M - p if bit else 0)
        if s < L:
            pos -= 2
            ensure(pos >= 0, "short")
            s = (s << 16) + int.from_bytes(buf[pos : pos + 2], "little")
    ensure(s == L and pos == 0, "terminal")
    return np.frombuffer(out, np.bool_)
