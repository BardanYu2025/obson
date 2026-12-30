"""Independent level visits audit on previously fixed training-only groups."""

import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EDGE_LEFT, EDGE_RIGHT = [0, 0, 1], [1, 2, 2]
TOL = 1e-10


def ensure(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    return json.loads(p.read_text())


def save(p, data):
    with p.open("x") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        f.write("\n")


def digest(data):
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def verify():
    r = ROOT / "release.json"
    for k, h in read(r)["files"].items():
        ensure(sha(ROOT / k) == h, k)
    return sha(r)


def norm(x):
    den = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(den > 1e-12, den, 1.0) * (den > 1e-12)


def centered(x):
    # Integer distances before subtraction, rejection of numerically empty surfaces.
    h = x - x.mean(2, keepdims=True)
    h = h - h.mean(1, keepdims=True)
    return norm(h.reshape(len(x), -1))


def teacher(q):
    # 256 samples. Pairwise sums are exact integers on the input tape.
    a, b = np.split(q.astype("f8"), 2, axis=1)
    distance = -np.abs(a[:, :, None] - b[:, None, :])
    parts = []
    for m in (4, 16):
        surface = distance.reshape(len(q), m, 128 // m, m, 128 // m).mean((2, 4))
        parts.append(centered(surface))
    return np.concatenate(parts, axis=1) / np.sqrt(2)


def shifted(r):
    return np.concatenate(
        [
            np.roll(x.reshape(len(r), m, m), m // 2, axis=1).reshape(len(r), -1)
            for x, m in zip(np.split(r, [16], axis=1), (4, 16))
        ],
        1,
    )


def exam(q):
    # Every test phase uses exactly 16 even-numbered closing quotes.
    early, late = np.split(q.reshape(len(q), 16, 16), 2, axis=1)
    sorted_price = np.sort(early, axis=-1)
    inside = (late[:, None, :, :] >= sorted_price[:, :, None, 4:5]) & (
        late[:, None, :, :] <= sorted_price[:, :, None, 11:12]
    )
    entry = inside[:, :, :, 1:] & ~inside[:, :, :, :-1]
    return centered(inside.sum(-1)), centered(entry.sum(-1))


def observations(x):
    o, high, low, c = x.transpose(2, 0, 1)
    early = high[:, ::2] + low[:, ::2]
    late = c[:, 1::2]
    t = teacher(early)
    same = teacher(late)
    stay, enter = exam(late)
    price = x.astype("f8")
    levels = price - price.mean((1, 2), keepdims=True)
    div = high.max(1) - low.min(1)
    div = np.where(div > 0, div, 1)
    hist = c.reshape(len(c), 16, 32)
    means = hist.mean(2)
    width = high.reshape(len(c), 16, 32).max(2) - low.reshape(len(c), 16, 32).min(2)
    mn = norm(means - means.mean(1, keepdims=True))
    halves = means.reshape(len(c), 2, 8)
    sides = norm(halves - halves.mean(2, keepdims=True))
    outer = (sides[:, 0, :, None] * sides[:, 1, None, :]).reshape(len(c), -1)
    avg = (halves[:, 1].mean(1) - halves[:, 0].mean(1)) / div
    d = np.sign(c[:, 255] - o[:, 0]) * np.sign(c[:, -1] - o[:, 256])
    net = (c[:, -1] - o[:, 0]) / div
    return dict(
        teacher=t,
        repeat=same,
        stay=stay,
        enter=enter,
        ohlc=norm(levels.reshape(len(x), -1)),
        close=(c - c.mean(1, keepdims=True)) / div[:, None],
        means=mn,
        width=norm(width),
        square=(mn[:, :, None] * mn[:, None, :]).reshape(len(x), -1),
        levels=avg[:, None],
        unsigned=np.abs(avg[:, None]),
        direction=d[:, None],
        net=net[:, None],
        outer=outer,
    )


def quiet(x):
    c = x[:, :, 3]
    hi = x[:, :, 1].max(1)
    lo = x[:, :, 2].min(1)
    side = np.sign(2 * c - hi[:, None] - lo[:, None])
    index = np.maximum.accumulate(np.where(side != 0, np.arange(c.shape[1]), 0), axis=1)
    live = np.take_along_axis(side, index, axis=1)
    return (4 * np.abs(c[:, -1] - x[:, 0, 0]) <= hi - lo) & (
        (live[:, 1:] * live[:, :-1] < 0).sum(1) >= 4
    )


def score(x, y=None):
    def dif(a):
        b = a.reshape(-1, 3, 2, a.shape[-1])
        return b[:, :, 0] - b[:, :, 1]

    left = dif(x)
    right = left if y is None else dif(y)
    s = np.sum(left[:, EDGE_LEFT] * right[:, EDGE_RIGHT], axis=2)
    return np.sign(s) * (np.abs(s) > TOL)
