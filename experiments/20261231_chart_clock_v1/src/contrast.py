"""All probes are fixed before receiving any encodings. Operates on numpy arrays."""

import numpy as np

# Pairs of angular frequencies, no per-chart bandwidth tuning.
OMEGA = np.random.default_rng(326183).standard_normal((2, 12))
LAGS = (1, 2, 4)


def log_path(q):
    y = 10000 * np.log(q.astype(np.float64) / q[:, :1, :1])
    scale = (
        (y[..., 1] - y[..., 2]).sum(1) + np.abs(y[:, 1:, 0] - y[:, :-1, 3]).sum(1)
    ) / q.shape[1]
    scale[scale == 0] = 1.0
    return y / scale[:, None, None]


def law(c, lags=LAGS):
    # Include first observed close; no fictitious close preceding the window.
    joint = []
    product = []
    cov = []
    for d in lags:
        r = (c[:, d:] - c[:, :-d]) / np.sqrt(d)
        a, b = r[:, :-d], r[:, d:]
        aa = a[:, :, None] * OMEGA[0]
        bb = b[:, :, None] * OMEGA[1]
        x, y = np.cos(aa).mean(1), np.sin(aa).mean(1)
        u, v = np.cos(bb).mean(1), np.sin(bb).mean(1)
        joint.append(
            np.concatenate((np.cos(aa + bb).mean(1), np.sin(aa + bb).mean(1)), 1)
        )
        product.append(np.concatenate((x * u - y * v, x * v + y * u), 1))
        cov.append((a * b).mean(1) - a.mean(1) * b.mean(1))
    j, p = np.stack(joint, 1), np.stack(product, 1)
    return dict(J=j, M=p, C=j - p, cov=np.stack(cov, 1))


def triple(q, lags=LAGS):
    # Three successive non-overlapping midpoint moves vs independent resampling
    # of their signs. Exact quotes for equal midpoint decisions.
    mid = q[..., 1] + q[..., 2]
    out = []
    for d in lags:
        s = np.sign(mid[:, d:] - mid[:, :-d])
        u, v, w = s[:, : -2 * d], s[:, d:-d], s[:, 2 * d :]
        row = []
        for mode in (1, -1):
            z = 0.0
            for side in (1, -1):
                a, b, c = (u == side), (v == mode * side), (w == side)
                z = z + (a & b & c).mean(1) - a.mean(1) * b.mean(1) * c.mean(1)
            row.append(z)
        out.extend(row)
    return np.stack(out, 1)


def contrast(x):
    # Within each quartet compare aligned assignments (a,c),(b,d) vs crossed.
    a, b, c, d = x.astype("f8").reshape(len(x) // 4, 4, -1).transpose(1, 0, 2)
    return ((a - b) * (c - d)).sum(1)


def score(z, answer):
    pred = contrast(z)
    good = np.abs(answer) > 1e-11
    sign = np.where(np.abs(pred) < 1.0e-11, 0, np.sign(pred))
    correct = 0.5 * (1 + sign * np.sign(answer))
    return np.where(good, correct, -1.0)


def features(q, lags, stats):
    x = log_path(q)
    c = x[..., 3]
    v = law(c, lags)
    out = {
        "prices": x,
        "increments": np.diff(c, axis=1),
        "range": x[..., 1] - x[..., 2],
    }
    for k, a in v.items():
        mu, rms = stats[k]
        out[k] = (a - mu) / rms
    return out


def calibrate(v):
    m = {}
    for k, a in v.items():
        mu = a.mean(0)
        var = ((a - mu) ** 2).mean(0)
        if var.ndim == 2:
            var = var.sum(1, keepdims=True)
        m[k] = mu, np.sqrt(np.maximum(var, 1e-12))
    return m


def walk(n, seed):
    # Independent test source. Same 16 up / 16 down steps, same size, same
    # opening, closing, and constant quote wicks. Rank autocorrelated innovations.
    rng = np.random.default_rng(seed)
    eps = rng.normal(size=(n, 32))
    r = rng.uniform(-0.94, 0.94, (n,))
    for i in range(1, 32):
        eps[:, i] = r * eps[:, i - 1] + np.sqrt(1 - r * r) * eps[:, i]
    sign = np.where(eps > np.median(eps, axis=1, keepdims=True), 1.0, -1.0)
    # exact integer jumps to keep the midpoint tie count meaningful
    c = 10000 + (4 * sign).cumsum(1)
    o = c - 4 * sign
    return np.stack([o, np.maximum(o, c) + 2, np.minimum(o, c) - 2, c], 2)


def edit(q):
    y = q.copy()
    o = q[::4, :16, 0]
    delta = q[::4, :16, 3] - o
    order = np.random.default_rng(889946).random(delta.shape).argsort(1)
    u = np.take_along_axis(delta, order, axis=1)
    c = o[:, :1] + u.cumsum(1)
    a = c - u
    y[::4, :16, :] = np.stack([a, np.maximum(a, c) + 2, np.minimum(a, c) - 2, c], 2)
    if not np.array_equal(y[:, 16:], q[:, 16:]) or not np.array_equal(
        y[::4, 15, 3], q[::4, 15, 3]
    ):
        raise ValueError("edit locality")
    return y


def clock(c):
    # Unit RMS of the bar index. Prices already in within-window scale units.
    t = np.arange(c.shape[1], dtype="f8")
    t = (t - t.mean()) / t.std()
    y = c - c.mean(1, keepdims=True)
    y = y / np.sqrt((y * y).mean(1, keepdims=True) + 0.01)
    a = np.exp(1j * t[:, None] * OMEGA[0])
    b = np.exp(1j * y[:, :, None] * OMEGA[1])
    dif = (a[None] * b).mean(1) - a.mean(0) * b.mean(1)
    return np.concatenate((dif.real, dif.imag), 1)[:, None, :]


def combined(c, lags=LAGS):
    return dict(**law(c, lags), G=clock(c))


def laterality(q):
    m = q[:, :, 1] + q[:, :, 2]
    sign = np.sign(m - np.median(m, axis=1, keepdims=True))
    return sign.reshape(len(q), 4, -1).mean(2)


def benchmarks(q, lags, stats):
    out = features(q, lags, stats)
    y = out["prices"][:, :, 3]
    y = y - y.mean(1, keepdims=True)
    out["centered"] = y / np.sqrt((y * y).mean(1, keepdims=True) + 0.01)
    out["slope"] = (y * np.arange(y.shape[1])).mean(1, keepdims=True)
    out["G"] = (clock(y) - stats["G"][0]) / stats["G"][1]
    return out


def tasks(q, lags, unseen):
    return dict(local=triple(q, lags), time=laterality(q), new=triple(q, unseen))


def compare(zs, truth):
    out = {}
    for label, values in truth.items():
        ans = contrast(values)
        out[label + "_sign"] = np.where(np.abs(ans) > 1e-11, np.sign(ans), 0.0).tolist()
        out[label] = {k: score(v, ans).tolist() for k, v in zs.items()}
    return out
