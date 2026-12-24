"""One first read, fixed before queries. Matrix arithmetic on four prices."""

import numpy as np

N = 512
D = 4 * N
K = 32
BASE = 2**24
NAMES = ("fixed", "adaptive", "uniform", "same_count", "free_address")


def scale(bars):
    assert bars.shape[1:] == (N, 4) and bars.dtype == np.int64
    o, h, low, c = bars.transpose(2, 0, 1)
    assert (low > 0).all() and (low <= np.minimum(o, c)).all()
    assert (h >= np.maximum(o, c)).all() and h.max() < BASE**2
    start = o[:, 0]
    unit = (h.max(1) - low.min(1)).clip(min=1)
    addr = np.stack([start // BASE, start % BASE, unit // BASE, unit % BASE], 1)
    return (bars.reshape(-1, D) - start[:, None]) / unit[:, None], addr


def basis(scatter):
    assert scatter.shape == (D, D)
    eig, v = np.linalg.eigh(scatter)
    assert eig[-256] > 0
    table = v[:, :-257:-1].T.copy()
    # Canonical sign for same-platform replay. No labels or queries.
    table *= np.sign(table[np.arange(len(table)), np.argmax(abs(table), 1)])[:, None]
    np.testing.assert_allclose(table @ table.T, np.eye(256), rtol=0, atol=2e-10)
    return table


def write(x, table, mode):
    assert mode in NAMES and x.shape[1] == D and table.shape == (256, D)
    if mode == "uniform":
        return x.reshape(-1, K, D // K).mean(2).astype("f4")
    if mode in ("fixed", "same_count"):
        n = K if mode == "fixed" else 24
        return (x @ table[:n].T).astype("f4")
    n = K if mode == "free_address" else 24
    a = x @ table.T
    ix = np.argsort(-abs(a), axis=1, kind="stable")[:, :n]
    vals = np.take_along_axis(a, ix, 1)
    if mode == "free_address":
        return np.hstack((vals, ix)).astype("f4")  # over-budget diagnostic
    code = ix.reshape(-1, 8, 3) @ np.array([65536, 256, 1])
    assert code.max() < BASE
    return np.hstack((vals, code)).astype("f4")


def coordinates(head, mode):
    assert head.dtype == np.float32
    a = np.zeros((len(head), 256))
    if mode == "adaptive":
        code = head[:, 24:].astype(np.int64)
        assert (head[:, 24:] == code).all() and code.min() >= 0 and code.max() < BASE
        ix = ((code[:, :, None] // [65536, 256, 1]) % 256).reshape(-1, 24)
    elif mode == "free_address":
        ix = head[:, 32:].astype(np.int64)
    else:
        assert mode in ("fixed", "same_count")
        ix = np.broadcast_to(np.arange(head.shape[1]), head.shape)
    assert (np.diff(np.sort(ix, axis=1), axis=1) > 0).all()
    a[np.arange(len(head))[:, None], ix] = head[:, : ix.shape[1]]
    return a, ix


def read(head, table, mode):
    if mode == "uniform":
        coord = ((np.arange(N) + 0.5) / 16 - 0.5).clip(0, K - 1)
        i = coord.astype(int)
        y = head[:, i] * (1 - coord + i) + head[:, (i + 1).clip(max=K - 1)] * (
            coord - i
        )
        return np.repeat(y, 4, 1)
    return coordinates(head, mode)[0] @ table


def pack(x, addr, head, table, mode):
    assert mode in ("adaptive", "fixed")
    assert head.shape == (len(x), K)
    a, ix = coordinates(head, mode)
    actual = x @ table.T
    ii = np.arange(len(x))[:, None], ix
    a[ii] = actual[ii]
    z = np.zeros((len(x), 4096), np.float32)
    z[:, :K] = head
    z[:, K : K + 4] = addr
    z[:, K + 4 : K + 4 + D] = x - a @ table
    assert np.isfinite(z).all()
    return np.frombuffer(z.tobytes(), dtype=np.float32).reshape(z.shape)


def restore(z, table, mode):
    assert z.dtype == np.float32 and z.shape[1] == 4096
    a, ix = coordinates(z[:, :K], mode)
    h = z[:, K : K + 4].astype(np.int64)
    anchor = h[:, 0] * BASE + h[:, 1]
    unit = h[:, 2] * BASE + h[:, 3]
    r = z[:, K + 4 : K + 4 + D].astype(float)
    leak = r @ table.T
    ii = np.arange(len(z))[:, None], ix
    delta = np.zeros_like(a)
    delta[ii] = leak[ii]
    fine = r + (a - delta) @ table
    return (fine * unit[:, None] + anchor[:, None]).reshape(-1, N, 4), abs(delta).max()
