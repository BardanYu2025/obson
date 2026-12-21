import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as windows


def role(prior, high, close):
    # above, intrabar-only crossing, untouched (including a tie)
    return (close <= prior).astype("i1") + (high <= prior).astype("i1")


def roll(a, width):
    return windows(a, width, axis=-1)[..., 512 - width :, :]


def find_wicks(p, far, limit, lower=False):
    # Mirror prices only for selecting lower-wick questions. Require a change in
    # role if only the unique wick is removed. Use the entire past in the far case.
    out = []
    for ix in range(0, len(p.grid), 24):
        g = p.grid[ix : ix + 24]
        if lower:
            g = -g[..., [0, 2, 1, 3]]
        h = g[..., 1]
        k = 511 if far else 32
        hist = windows(h, k, axis=-1)[..., 511 - k : -1, :]
        top = hist.max(-1)
        at = hist.argmax(-1)
        lag = k - at
        idx = np.arange(224) + 511 - lag
        body = np.take_along_axis(np.maximum(g[..., 0], g[..., 3]), idx, axis=2)
        other = np.where(hist == top[..., None], -(2**45), hist).max(-1)
        alt = np.maximum(body, other)
        end = h[..., 511:]
        close = g[..., 511:, 3]
        a = role(top, end, close)
        b = role(alt, end, close)
        good = ((hist == top[..., None]).sum(-1) == 1) & (a != b) & (top > body)
        if far:
            good &= lag > 32
        i, j = np.where(good.any(-1))
        at_end = good[i, j].argmax(-1)
        for r, s, t in zip(i, j, at_end):
            out.append([ix + r, t, s, 511 - lag[r, s, t], a[r, s, t], b[r, s, t]])
    arr = np.asarray(out, "i8").reshape(-1, 6)
    if not len(arr):
        raise ValueError("no isolated wick counterfactuals")
    return arr[np.random.default_rng(900 + int(far)).permutation(len(arr))[:limit]]


WICK_GROUPS = (
    ("near", False, False),
    ("far", True, False),
    ("near_low", False, True),
    ("far_low", True, True),
)
