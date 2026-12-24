"""Conditional second-moment scores. All statistics come from earlier products."""

import numpy as np

K, J, R = 24, 8, 32


def gram_rows(x):
    return (x[:, :, None] * x[:, None, :]).reshape(len(x), -1)


def unit(x):
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(n > 0, n, 1.0)


def features(a, q):
    # Neither price units, detailed observations nor desired time addresses are arguments.
    assert a.ndim == 2 and a.shape[1] == K and a.dtype == np.float32
    a = a.astype(float)
    pair = gram_rows(unit(a / q["std"]))
    motion = unit(a @ q["delta"]) ** 2
    return motion, pair


def train_maps(a, y, q):
    motion, pair = features(a, q)
    return dict(
        mu=motion.mean(0),
        center=pair.mean(0),
        cross=(pair - pair.mean(0)).T @ y / len(pair),
    )


def predict(a, v, q):
    motion, pair = features(a, q)
    s = (motion - v["mu"]) @ q["local"]
    c = (pair - v["center"]) @ v["cross"]
    return s, c


def fit(table, tape, group):
    # The PCA basis and variances are common to the three source groups.
    assert tape.shape == (len(group), K + R) and len(np.unique(group)) == 3
    a = tape[:, :K].astype("f4")
    y = tape[:, K:]
    d = (y * y).mean(0)
    assert np.all(d > 0)
    # Derivative of an approximate four-price mean, relative to first open.
    path = table[:K].reshape(K, 512, 4).mean(2)
    delta = np.diff(path, axis=1, prepend=np.zeros((K, 1)))
    # At each bar use the four rows of the residual basis as local directions.
    m = (
        table[K : K + R].reshape(R, 512, 4).transpose(1, 0, 2)
        * np.sqrt(d)[None, :, None]
    )
    local = (m @ m.transpose(0, 2, 1)).reshape(512, R * R)
    q = dict(
        base=np.diag(d),
        std=np.sqrt((a.astype(float) ** 2).mean(0)),
        delta=delta,
        local=local,
    )
    assert (q["std"] > 0).all()
    target = gram_rows(y) - q["base"].ravel()
    # Learn only two global scales. No own-sample kernel term in the cross-group scale calculation.
    g = np.zeros((3, 3))
    for f in np.unique(group):
        keep = group != f
        v = train_maps(a[keep], target[keep], q)
        s, c = predict(a[~keep], v, q)
        b = np.array([s.ravel(), c.ravel(), target[~keep].ravel()])
        g += b @ b.T
    p = np.sqrt(np.maximum(np.diag(g)[:2], 0.0))
    p = np.where(p == 0, 1.0, p)
    h = g[:2, :2] / np.outer(p, p)
    mix = np.linalg.lstsq(h, g[:2, 2] / p, rcond=1.0e-12)[0] / p
    q.update(train_maps(a, target, q))
    q.update(mix=mix, single=g[:2, 2] / (p * p), coef_gram=g)
    assert all(np.isfinite(z).all() for z in q.values())
    return q


def frame(a, q, mode):
    if mode == "fixed":
        return np.broadcast_to(np.eye(R)[:, :J], (len(a), R, J))
    s, c = predict(a, q, q)
    if mode == "motion":
        score = s * q["single"][0]
    elif mode == "kernel":
        score = c * q["single"][1]
    else:
        assert mode in ("shared", "diagonal")
        score = s * q["mix"][0] + c * q["mix"][1]
    score = score.reshape(-1, R, R) + q["base"]
    if mode == "diagonal":
        choice = np.argsort(
            -np.diagonal(score, axis1=1, axis2=2), axis=1, kind="stable"
        )[:, :J]
        return np.eye(R)[choice].transpose(0, 2, 1)
    _, vectors = np.linalg.eigh((score + score.transpose(0, 2, 1)) * 0.5)
    v = vectors[:, :, : -J - 1 : -1].copy()
    signed = np.take_along_axis(v, abs(v).argmax(1, keepdims=True), axis=1)
    return v * np.sign(signed)


def project(y, v):
    return (y[:, None, :] @ v)[:, 0, :]


def expand(b, v):
    return (v @ b[:, :, None])[:, :, 0]


def write(x, table, q, mode):
    y = x @ table[: K + R].T
    a = y[:, :K].astype("f4")
    v = frame(a, q, mode)
    b = project(y[:, K:], v)
    actual = np.hstack((y[:, :K], b))
    return actual.astype("f4"), actual, v


def preview(head, table, q, mode):
    assert head.dtype == np.float32 and head.shape[1] == K + J
    v = frame(head[:, :K], q, mode)
    return decode(head.astype(float), v, table), v


def decode(h, v, table):
    return np.hstack((h[:, :K], expand(h[:, K:], v))) @ table[: K + R]
