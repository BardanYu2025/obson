"""Error compensation in the unread part only. Public first read is unchanged."""

import numpy as np
from .codec import D, BASE
from .query import K, R, decode, project, frame


def split(r):
    hi = r.astype("f4")
    ulp = np.spacing(abs(hi)).astype(float)
    ratio = (r - hi) / ulp
    assert abs(ratio).max() <= 0.500001
    # Three unsigned 16-bit offsets fit exactly in two integer-valued float32s.
    w = np.rint(ratio * 65534).astype(np.int64) + 32768
    assert w.min() >= 0 and w.max() < 65536
    u = np.pad(w, ((0, 0), (0, 1))).reshape(len(w), -1, 3) @ np.array([2**32, 65536, 1])
    return hi, np.hstack((u // BASE, u % BASE)).astype("f4")


def join(hi, lo):
    a, b = np.split(lo.astype(np.int64), 2, axis=1)
    u = a * BASE + b
    delta = ((u[:, :, None] // [2**32, 65536, 1]) % 65536).reshape(len(u), -1)[
        :, :D
    ] - 32768
    return hi.astype(float) + delta / 65534 * np.spacing(abs(hi)).astype(float)


def pack(x, addr, head, actual, v, table):
    assert np.array_equal(actual.astype("f4"), head)
    r = x - decode(actual, v, table)
    hi, lo = split(r)
    full = np.hstack([head, addr, actual - head, hi, lo]).astype("f4")
    assert full.shape[1] == 3482 and np.isfinite(full).all()
    z = np.pad(full, ((0, 0), (0, 4096 - full.shape[1])))
    return np.frombuffer(z.tobytes(), dtype=np.float32).reshape(z.shape)


def restore(z, table, q, mode, compensate=True):
    assert z.shape[1] == 4096 and z.dtype == np.float32
    v = frame(z[:, :K], q, mode)
    h = z[:, :32].astype(float)
    a = z[:, 32:36].astype(np.int64)
    unit = a[:, 2] * BASE + a[:, 3]
    anchor = a[:, 0] * BASE + a[:, 1]
    hi = z[:, 68 : 68 + D]
    if compensate:
        h += z[:, 36:68]
        r = join(hi, z[:, 68 + D : 3482])
    else:
        r = hi.astype(float)
    leak = r @ table[: K + R].T
    direct = np.hstack((leak[:, :K], project(leak[:, K:], v)))
    x = r + decode(h - direct, v, table)
    return (x * unit[:, None] + anchor[:, None]).reshape(-1, 512, 4), float(
        abs(direct).max()
    )
