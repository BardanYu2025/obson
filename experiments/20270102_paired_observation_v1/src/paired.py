"""Closed-form moments, no market network or model checkpoint."""

import numpy as np
from base import ensure

D = 5


def contrast():
    # Helmert coordinates for six centered values. The scores do not depend on this basis.
    h = np.zeros((D, D + 1))
    for i in range(1, D + 1):
        h[i - 1, :i] = 1
        h[i - 1, i] = -i
        h[i - 1] /= np.sqrt(i * (i + 1))
    return h


H = contrast()


def norm(x):
    s = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(s > 0, s, 1.0)


def masks(width, shift):
    ensure(width in (4, 6) and shift in (0, 1), "clock")
    left = shift + np.arange(12) * width
    right = left + width // 2
    ensure(
        np.diff(np.sort(np.r_[left, right])).min() >= 2 and right[-1] < 12 * width,
        "shared address",
    )
    return left, right


def coords(bars, width, shift):
    x, y = masks(width, shift)

    def view(ids, i, j):
        a = bars[:, :, ids, i] + bars[:, :, ids, j]
        a = a.reshape(*a.shape[:2], 2, 6)
        z = norm((a - a[..., :1]) @ H.T)
        return z[:, :, 0], z[:, :, 1]

    # Calibration uses OC then HL. Later and withheld products get the other phase and fields.
    return (*view(x, shift, 3 - shift), *view(y, 1 - shift, 2 + shift))


def reflected(bars, coin):
    # Restore gaps and OHLC after independently reflecting each minute, including its opening gap.
    o, h, lo, c = bars.transpose(3, 0, 1, 2)
    u = h - o
    v = o - lo
    gap = np.diff(np.stack((np.roll(c, 1, axis=2), o), -1), axis=-1)[..., 0]
    gap[:, :, 0] = 0
    close = c - o
    end = o[:, :, :1] + np.cumsum(coin * (gap + close), axis=-1)
    start = end - coin * close
    b = np.stack(
        (
            start,
            start + np.where(coin > 0, u, v),
            start - np.where(coin > 0, v, u),
            end,
        ),
        -1,
    )
    ensure(
        b.min() > 0 and np.array_equal(b[..., 1] - b[..., 2], h - lo), "minute range"
    )
    ensure(
        np.array_equal(b[:, :, 1:, 0] - end[:, :, :-1], coin[:, :, 1:] * gap[:, :, 1:]),
        "gap",
    )
    return b


def outer(a, b):
    return (a[..., None] * b[..., None, :]).reshape(*a.shape[:-1], D * D)


def cases(x):
    a, b, c, d = x
    return outer(a, b), outer(c, d), outer(a, b[:, ::-1]), outer(c, d[:, ::-1])


def sym(a):
    return (a + a.T) * 0.5


def between(a, b):
    return sym(a.reshape(-1, D * D).T @ b.reshape(-1, D * D) / (a.size // (D * D)))


def moments(x):
    a, b, c, d = cases(x)
    return dict(
        observed=between(a, b), cross=between(c, d), other=between(a, b[:, ::-1])
    )


def eigen(x):
    v, u = np.linalg.eigh(sym(x))
    w = u[:, -1]
    if w[np.argmax(abs(w))] < 0:
        w = -w
    return w, v


def top1(w):
    u, s, v = np.linalg.svd(w.reshape(D, D))
    return np.outer(u[:, 0], v[0]).ravel(), s


def rank_one(x):
    # Fixed deterministic search for a strong separable control. No claim of global optimality.
    q = x.reshape(D, D, D, D)
    seeds = [*np.eye(D), *np.linalg.svd(eigen(x)[0].reshape(D, D))[2]]
    out = []
    for v in seeds:
        for _ in range(24):
            u = np.linalg.eigh(sym(np.einsum("ijkl,j,l->ik", q, v, v)))[1][:, -1]
            v = np.linalg.eigh(sym(np.einsum("ijkl,i,k->jl", q, u, u)))[1][:, -1]
        out.append(np.outer(u, v).ravel())
    return max(out, key=lambda z: z @ x @ z)


def subspace(skew):
    unit = np.eye(D)
    rows = []
    for i in range(D):
        if not skew:
            rows.append(np.outer(unit[i], unit[i]).ravel())
        for j in range(i):
            p = np.outer(unit[i], unit[j])
            rows.append((p + (-1 if skew else 1) * p.T).ravel() / np.sqrt(2))
    return np.stack(rows, axis=1)


def estimate(actual, null):
    local = actual["observed"] - actual["cross"]
    centered = local - (null["observed"] - null["cross"])
    w, e = eigen(centered)
    first, s = top1(w)
    price = eigen(actual["observed"])[0]
    gap = e[-1] - e[-2]
    # On the unit sphere the top overlap with a rank-one matrix is its largest singular value.
    upper = e[-2] + gap * s[0] ** 2
    times = np.arange(6)
    # Strong fixed comparator: the two main axes of an integrated white-noise walk.
    basis = np.linalg.eigh(H @ np.minimum.outer(times, times) @ H.T)[1]
    lead = basis[:, -1]
    nxt = basis[:, -2]
    pair = np.outer(lead, nxt)
    skew = subspace(True)
    modes = dict(
        walk=np.outer(lead, lead).ravel(),
        walk_order=(pair - pair.T).ravel() / np.sqrt(2),
        raw_order=skew @ eigen(skew.T @ actual["observed"] @ skew)[0],
        joint=w,
        raw=price,
        independent=eigen(actual["cross"])[0],
        reflection=eigen(null["observed"])[0],
        local=eigen(local)[0],
        raw_simple=rank_one(actual["observed"]),
        simple=rank_one(centered),
        truncated=first,
        fixed=np.eye(D).ravel() / np.sqrt(D),
    )
    for key, signed in [("symmetric", False), ("ordered", True)]:
        t = subspace(signed)
        modes[key] = t @ eigen(t.T @ centered @ t)[0]
    ensure(all(abs(z @ z - 1) < 1e-9 for z in modes.values()), "norm")
    ensure(
        modes["simple"] @ centered @ modes["simple"] <= upper + 1e-10, "separable bound"
    )
    desc = dict(
        eigenvalues=e.tolist(),
        singular=s.tolist(),
        rank_one_bound=float(upper),
        skew_power=float(
            np.linalg.norm((w.reshape(D, D) - w.reshape(D, D).T) / 2) ** 2
        ),
        directions={k: v.tolist() for k, v in modes.items()},
        early={k: float(v @ centered @ v) for k, v in modes.items()},
    )
    return modes, desc


def dot(a, b):
    return (a * b).mean(1)


def scores(x, w):
    w = np.stack(list(w.values()), axis=1)
    a, b, c, d = cases(x)

    def cross(u, v):
        return dot(u @ w, v @ w)

    return dict(
        observed=cross(a, b),
        cross=cross(c, d),
        other=cross(a, b[:, ::-1]),
        # Isotropic average of every unit bilinear direction, no one random draw.
        isotropic=(dot(a, b) - dot(c, d)).mean(1),
    )


def swaps(x, w):
    a, b, c, d = x
    u = outer(a, b) - outer(b, a)
    v = outer(c, d) - outer(d, c)
    return dot(u @ w, v @ w) / 4


def mirror_average(bars, width, shift, fn, reps=8, seed=25002):
    rng = np.random.default_rng(seed)
    sums = {}
    for _ in range(reps):
        sign = rng.integers(0, 2, size=bars.shape[:-1], dtype=np.int8) * 2 - 1
        x = coords(reflected(bars, sign), width, shift)
        for k, v in fn(x).items():
            if k in sums:
                sums[k] += v
            else:
                sums[k] = v.copy()
    return {k: v / reps for k, v in sums.items()}
