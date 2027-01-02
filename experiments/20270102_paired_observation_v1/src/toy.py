"""The only encoder/decoder here is an algebraic witness on manufactured prices."""

from itertools import product
import numpy as np
from paired import D, H, masks, norm, coords, outer, between, estimate
from base import ensure


def world(seed):
    # Per leg, the strongest component repeats exactly across observers.
    # The weaker relation uses independent coordinates and orientation in the two views.
    data = np.asarray(list(product((-1, 1), repeat=5)))
    data = np.repeat(data, 16, axis=0)
    e, g, t, alpha, r = data.T
    i, j = np.tile(list(product(range(4), repeat=2)), (32, 1)).T
    frame = np.linalg.qr(np.random.default_rng(seed).normal(size=(D, D)))[0]

    def side(mode, sign):
        x = 3 * e[:, None] * frame[0] + sign[:, None] * frame[mode + 1]
        z = sign * t * np.where(mode % 2 == 0, 1, -1)
        y = 3 * g[:, None] * frame[0] + z[:, None] * frame[(mode ^ 1) + 1]
        return norm(x), norm(y)

    return (*side(i, alpha), *side(j, r)), t, e * g, frame


def independent(x):
    a, b, c, d = x
    t = np.einsum("ik,jl->ijkl", a.T @ c / len(a), b.T @ d / len(b)).reshape(
        D * D, D * D
    )
    return (t + t.T) / 2


def exact(x):
    a, b, c, d = x
    return dict(observed=between(outer(a, b), outer(c, d)), cross=independent(x))


def prices(x, width, shift, seed):
    # Synthetic always, 512 minutes, affinely shared shapes with unequal offsets and ranges.
    rng = np.random.default_rng(seed)
    n = len(x[0])
    c = rng.integers(-50, 51, size=(n, 512))
    o = np.roll(c, 1, axis=1)
    v = np.stack(
        [
            o,
            np.maximum(o, c) + rng.integers(0, 9, size=c.shape),
            np.minimum(o, c) - rng.integers(0, 9, size=c.shape),
            c,
        ],
        axis=-1,
    ).astype(float)
    for ix, a, b in zip(masks(width, shift), x[::2], x[1::2]):
        z = np.stack((a, b), axis=1) @ H
        s = rng.integers(10, 60, size=(n, 2, 1))
        off = rng.integers(-40, 41, size=(n, 2, 1))
        v[:, ix] = (z * s + off).reshape(n, 12, 1) + np.asarray([-1.0, 2.0, -2.0, 1.0])
    v += rng.integers(4000, 20001, size=(n, 1, 1))
    return v


def setup(width, shift, observer):
    ix = masks(width, shift)[observer]
    kind = observer ^ shift
    f = np.zeros(4)
    f[kind] = f[3 - kind] = 1 / np.sqrt(2)
    g = np.zeros((D, 512, 4))
    g[:, ix[6:]] = H[:, :, None] * f
    return ix, f, g


def state(y, w, conf):
    ix, f, g = conf
    x = y[:, ix[:6]] @ f
    a = norm((x - x[:, :1]) @ H.T)
    q = a @ w.reshape(D, D)
    ensure(abs(w @ w - 1) < 1e-10, "unit filter")
    # Orthogonal residual norm avoids catastrophic cancellation close to a full quarter turn.
    c = np.linalg.norm(w.reshape(D, D) - a[:, :, None] * q[:, None, :], axis=(1, 2))
    return np.einsum("bi,ijk->bjk", q, g), c


def encode(bars, w, conf):
    anchor = bars[:, 0, 0]
    x = bars - bars.mean((1, 2), keepdims=True)
    u = 1 / np.sqrt(x.shape[1] * 4)
    q, c = state(x, w, conf)
    t = (q * x).sum((1, 2))
    y = x - q * (t / (1 + c))[:, None, None] + u * t[:, None, None]
    return np.column_stack((anchor, y.reshape(len(x), -1)))


def decode(record, w, conf):
    anchor = record[:, 0]
    y = record[:, 1:].astype(float).reshape(len(anchor), 512, 4)
    u = 1 / np.sqrt(y.shape[1] * 4)
    q, c = state(y, w, conf)
    t = y.sum((1, 2)) * u
    z = y - u * t[:, None, None] + q * (t / (1 + c))[:, None, None]
    return z + (anchor - z[:, 0, 0])[:, None, None]


def direct(record):
    # Single unit direction on the saved numbers, no inverse, no labels.
    return record[:, 1:].astype(float).sum(1) / np.sqrt(2048)


def test_record(v, w, conf):
    rec = encode(v, w, conf)
    base = v - v.mean((1, 2), keepdims=True)
    diff = np.abs((rec[:, 1:] ** 2).sum(1) / (base**2).sum((1, 2)) - 1)
    compact = rec.astype(np.float32)
    full = decode(compact, w, conf)
    err = float(abs(full - v).max())
    ensure(err < 1e-3 and diff.max() < 1e-10, "precision")
    bare = rec.copy()
    bare[:, 1:] -= direct(rec)[:, None] / np.sqrt(2048)
    miss = float(np.abs(decode(bare, w, conf) - v).max())
    return direct(compact), [err, float(diff.max()), miss]


def demonstration(seed):
    x, t, pop, frame = world(seed)
    # Compute paired and crossed moments without labels. Correspondence is the only supervision.
    m = exact(x)
    zero = {k: np.zeros_like(q) for k, q in m.items()}
    modes, diag = estimate(m, zero)
    mat = m["observed"] - m["cross"]
    want = (
        sum(
            (-1.0) ** i * np.outer(frame[i + 1], frame[(i ^ 1) + 1]) for i in range(4)
        ).ravel()
        / 2
    )
    ensure(np.max(abs(mat - np.outer(want, want) / 400)) < 1e-11, "interaction")
    ensure(abs(diag["rank_one_bound"] - 1 / 1600) < 1e-11, "rank one bound")
    # Only the raw mode should follow the high energy distractor, up to global sign.
    a, b, c, d = x
    u = outer(a, b)
    ensure(abs(abs((u @ modes["raw"]) @ pop / len(t)) - 0.9) < 1e-10, "identity lure")
    ensure(abs(abs((u @ modes["joint"]) @ t / len(t)) - 0.05) < 1e-10, "target")
    # Embed the calibration world as legal OHLC. Recompute directions from the two disjoint masks.
    train = prices(x, 4, 0, seed + 202)
    y = coords(train[:, None], 4, 0)
    fresh = exact(tuple(q[:, 0] for q in y))
    recovered = estimate(fresh, zero)[0]
    for k in ("raw", "joint"):
        ensure(abs(abs(recovered[k] @ modes[k]) - 1) < 1e-9, "calibration")
    # Unseen sampling rate, phase, fields, base prices, shapes scaled independently, one extra wick.
    v = prices(x, 6, 1, seed + 404)
    wick = v.copy()
    wick[:, 311, 1] += 37
    delta = {}
    for k in ("raw", "joint"):
        r = []
        diag0 = []
        for obs in (0, 1):
            conf = setup(6, 1, obs)
            w = recovered[k]
            s, ex = test_record(v, w, conf)
            s1, ex1 = test_record(wick, w, conf)
            ensure(ex[2] > 0.1 and (np.sign(s1) == np.sign(s)).all(), "one wick")
            full = decode(encode(v, w, conf).astype(np.float32), w, conf)
            alt = decode(encode(wick, w, conf).astype(np.float32), w, conf)
            response = alt - full
            response[:, 311, 1] -= 37
            ensure(abs(response).max() < 1e-3, "one wick reconstruction")
            diag0.append(
                [
                    max(ex[0], ex1[0]),
                    max(ex[1], ex1[1]),
                    ex[2],
                    float(abs(response).max()),
                ]
            )
            r.append(np.sign(s))
        # All pairs of independently chosen observations, no fitted sign.
        pred = r[0][:, None] * r[1][None, :]
        truth = t[:, None] * t[None, :]
        keep = pop[:, None] == pop[None, :]
        acc = pred == truth
        ensure((pred != 0).all(), "ties")
        delta[k] = dict(
            scores=[
                float(acc.mean()),
                float(acc[keep].mean()),
                float(acc[~keep].mean()),
            ],
            rows=len(t),
            errors=diag0,
        )
    ensure(
        delta["joint"]["scores"] == [1.0] * 3 and delta["raw"]["scores"] == [0.5] * 3,
        "role",
    )
    return dict(
        seed=seed,
        raw_top=0.81,
        excess=float(diag["eigenvalues"][-1]),
        rank_one_bound=diag["rank_one_bound"],
        singular=diag["singular"],
        direct=delta,
    )
