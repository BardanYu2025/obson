import numpy as np
from .identity import CFG


def entries(c, r, n):
    mask = c > r[:, None]
    start = mask & ~np.pad(mask[:, :-1], ((0, 0), (1, 0)))
    ok = start[:, : len(c[0]) - n + 1].copy()
    for j in range(1, n):
        ok &= mask[:, j : j + ok.shape[1]]
    return ok.sum(1).astype(float)


def revision(old, now, k):
    # Compare exactly the same 510 bars, excluding both reference closes.
    c = old[:, 1:-1]
    if not np.array_equal(c, now[:, :-2]):
        raise ValueError("not aligned")
    return entries(c, now[:, -1], k) - entries(c, old[:, -1], k)


def structure(c):
    # First high vs first low, maximum stay above midrange and number of episodes.
    a = c[:, -97:]
    mid = 0.5 * (a.max(1) + a.min(1))
    inside = a > mid[:, None]
    idx = np.arange(1, a.shape[1] + 1)
    longest = (idx - np.maximum.accumulate(idx * ~inside, axis=1)).max(1)
    return np.stack(
        [np.sign(a.argmin(1) - a.argmax(1)), longest, entries(a, mid, 1)], 1
    )


def regression(x, y, center):
    x = np.asarray(x, dtype=np.float64)
    a = x.mean(0) if center else np.zeros(x.shape[1])
    b = y.mean(0) if center else np.zeros(y.shape[1])
    scale = x.std(0, ddof=1)
    scale[scale < 1e-7] = 1.0
    z = (x - a) / scale
    w = (
        np.linalg.solve(
            z.T @ z + np.eye(x.shape[1]) * len(x) * CFG["ridge"], z.T @ (y - b)
        )
        / scale[:, None]
    )
    return np.vstack([w, b - a @ w])


def macro(y, estimate):
    truth = np.sign(y).astype(int)
    guess = np.where(abs(estimate) >= CFG["cut"], np.sign(estimate), 0).astype(int)
    matrix = np.bincount((truth + 1) * 3 + guess + 1, minlength=9).reshape(3, 3)
    if matrix.sum(1).min() == 0:
        raise ValueError("unsupported class")
    return float((matrix.diagonal() / matrix.sum(1)).mean()), matrix, guess


def direction(y, x):
    return float(0.5 + 0.25 * (np.sign(x[y > 0]).mean() - np.sign(x[y < 0]).mean()))
