"""Isolated algebra on synthetic coordinates. No model, market, or fitting."""

import hashlib
import json
from pathlib import Path
import numpy as np

N = 4093
K = 1 / 3
ROOT = Path(__file__).resolve().parents[1]


def ensure(test):
    if not test:
        raise ValueError("identity or storage check failed")


def seal():
    src = (ROOT / "release.json").read_bytes()
    data = json.loads(src)
    ensure(data["id"] == ROOT.name)
    for p, h in data["files"].items():
        ensure(hashlib.sha256((ROOT / p).read_bytes()).hexdigest() == h)
    return hashlib.sha256(src).hexdigest()


def curve(t):
    return t + K * t * (t / (np.hypot(1, t) + 1))


def inverse(y):
    w = y + K
    r = K * np.hypot(w, np.sqrt(1 - K * K).astype(y.dtype))
    # Rationalize only for w>=0. The other branch has no cancellation.
    safe = np.where(w >= 0, w + r, 1)
    return np.where(w >= 0, y * ((y + 2 * K) / safe), (w - r) / (1 - K * K))


def norm(x):
    return np.linalg.norm(x.astype("f8"), axis=-1)


def store(y):
    meta = np.tile(np.array([512, 123.25, 0.3], dtype="<f4"), (len(y), 1))
    word = np.column_stack((meta, y)).astype("<f4", copy=False).tobytes()
    back = np.frombuffer(word, dtype="<f4").reshape(len(y), -1)
    ensure(back[:, :3].tobytes() == meta.tobytes())
    return back[:, 3:].copy()


def stability(x, q):
    x = x.astype("f4")
    t = x @ q
    u = curve(t)
    ensure(u.dtype == np.float32)
    c = inverse(store(u))
    ensure(c.dtype == np.float32)
    out = {}
    for key, a in [("linear", store(t)), ("smooth", c)]:
        d = norm(x - a @ q.T)
        g = norm(x)
        ensure(np.all(d[g == 0] == 0))
        out[key] = float(np.max(d / np.where(g == 0, 1, g)))
    return out


def effect(x):
    # Independent four-record path. Accumulate in float64 also for FP32.
    u = x.astype("f8")
    return ((u[0] - u[1]) - (u[2] - u[3])) / 4


def mixed(x, q, s):
    y = np.stack([x] * 4)
    y[:, :, 0] += s * np.array([1, 1, -1, -1])[:, None]
    y[:, :, N // 2] += s * np.array([1, -1, 1, -1])[:, None]
    a = y @ q
    b = y.astype("f4") @ q.astype("f4")
    signal = effect(curve(a))
    y32 = curve(b)
    ensure(y32.dtype == np.float32)
    approx = effect(store(y32.reshape(-1, N)).reshape(4, len(x), N))
    errors = norm(approx - signal) / np.maximum(norm(signal), 1e-30)
    return dict(
        linear_max=float(norm(effect(a)).max()),
        smooth_min=float(norm(signal).min()),
        smooth_median=float(np.median(norm(signal))),
        fp32_median=float(np.median(errors)),
        fp32_max=float(errors.max()),
    )


def witness():
    # The third artificial dimension is zero. There is no such condition
    # on the price network and this is not an architecture requirement.
    q = np.array([[0.5, -0.5, 2**-0.5], [0.5, -0.5, -(2**-0.5)], [2**-0.5, 2**-0.5, 0]])
    x = np.array([[a, b, 0.0] for a in [1, -1] for b in [1, -1]])
    z = curve(x @ q)
    g = z[:, :2].sum(1) - K * (np.sqrt(2) - 1)
    return dict(
        correct=int(((g > 0) == (x[:, 0] == x[:, 1])).sum()),
        margin=float(np.abs(g).min()),
        inverse_error=float(np.abs(inverse(z) @ q.T - x).max()),
    )


def run():
    stamp = seal()
    rng = np.random.default_rng(72331)
    q, _ = np.linalg.qr(rng.normal(size=(N, N)))
    a = rng.normal(size=(64, N))
    a[:2] = 0
    a[1, 0] = 1
    a[2] = 1
    f = q.astype("f4")
    stable = {str(s): stability(s * a, f) for s in [0, 0.0001, 1, 100, 10000]}
    x = rng.normal(size=(32, N))
    table = {str(s): mixed(x, q, s) for s in [0.01, 0.1, 1]}
    demo = witness()
    return dict(
        release=stamp,
        width=N,
        round_trip=stable,
        interaction=table,
        example=demo,
        checks=dict(
            stable=all(max(v.values()) < 1e-5 for v in stable.values()),
            contrast=all(
                v["linear_max"] < 1e-11 and v["smooth_min"] > 1e-10
                for v in table.values()
            ),
            example=demo["correct"] == 4 and demo["inverse_error"] < 1e-12,
            small_signal_risk=any(v["fp32_median"] > 0.10 for v in table.values()),
        ),
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
