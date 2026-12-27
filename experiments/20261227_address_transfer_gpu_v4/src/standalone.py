"""No torch, model, write matrix, or shared readout. Operates on detached arrays."""

import numpy as np

K = 32
REG = 0.01
SEED = 3861
SOURCES = ("content", "initial", "raw", "close", "summary")
SIGNS = ((-1, -1), (-1, 1), (1, -1), (1, 1))


def payload(record):
    if record.ndim != 2 or record.shape[1] != 4096 or record.dtype != np.float32:
        raise ValueError("Expected full FP32 records")
    x = record[:, 3:].copy()
    if not np.isfinite(x).all():
        raise ValueError("Non-finite serialized content")
    return x


def quotes(q):
    """Reference features, never combined with learned content."""
    x = np.log(q / q[:, :1, :1]) * 1e4
    close = x[:, :, 3]
    drift = close[:, -1]
    span = x[:, :, 1].max(1) - x[:, :, 2].min(1)
    vol = np.sqrt(np.mean(np.diff(close, axis=1) ** 2, axis=1))
    a = np.stack((drift, span, vol), 1)
    # Reproduce the relative price scale used on the clean input.
    scale = (
        (x[:, :, 1] - x[:, :, 2]).sum(1) + np.abs(x[:, 1:, 0] - close[:, :-1]).sum(1)
    ) / 512
    x /= np.where(scale > 0, scale, 1.0)[:, None, None]
    return dict(raw=x.reshape(len(q), -1), close=x[:, :, 3], summary=a)


def order(hl):
    """+1 means low before high. Equal or non-unique extremes are unresolved."""
    h, low = hl[:, :, 0], hl[:, :, 1]
    ok = ((h == h.max(1, keepdims=True)).sum(1) == 1) & (
        (low == low.min(1, keepdims=True)).sum(1) == 1
    )
    return (np.sign(h.argmax(1) - low.argmin(1)) * ok).astype("i1")


def cells(drift, y):
    return np.stack([(np.sign(drift) == a) & (y == b) for a, b in SIGNS], 1)


def levels(x):
    """Eight continuous targets: high and low of four fixed 8-bar intervals."""
    x = x.reshape(-1, 512, 4)
    h = np.stack([x[:, i : i + 8, 1].max(1) for i in (0, 120, 384, 504)], 1)
    low = np.stack([x[:, i : i + 8, 2].min(1) for i in (0, 120, 384, 504)], 1)
    y = np.stack((h, low), 2)
    return (y - y.mean(1, keepdims=True)).reshape(len(x), 8)


def cross(pred):
    s = pred.reshape(-1, 4, 2) * [1, -1]
    return np.sign(s[:, 2:, None] - s[:, None, :2]).astype("i1")


def pool(reference, query, r_prod, q_prod):
    """Top K by nuisance distance. No extreme order used on either side."""
    if len(reference) < K:
        raise ValueError("too few references")
    sd = reference.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    ids, distances = [], []
    for i in range(0, len(query), 128):
        s = slice(i, i + 128)
        d = ((query[s, None] - reference[None]) / sd) ** 2
        dist = d.sum(2)
        wrong = (np.sign(query[s, :1]) != np.sign(reference[None, :, 0])) | (
            q_prod[s, None] == r_prod[None]
        )
        # Flat queries have no direction. Fill deterministic placeholders, never score them.
        live = query[s, 0] != 0
        dist[wrong & live[:, None]] = np.inf
        ix = np.argsort(dist, axis=1, kind="stable")[:, :K]
        v = np.take_along_axis(dist, ix, 1)
        if not np.isfinite(v).all():
            raise ValueError("insufficient different-product same-direction gallery")
        ids.append(ix)
        distances.append(v)
    return np.concatenate(ids), np.concatenate(distances)


def unit(x):
    x = np.asarray(x, dtype=np.float64)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    # Zero-norm control windows are exact ties.
    return x / np.where(n > 0, n, 1.0)


def cosine(bank, x, ids):
    """No direction labels, targets, fitted transforms, calibration mean or raw prices."""
    if (
        x.ndim != 2
        or bank.ndim != 2
        or bank.shape[1] != x.shape[1]
        or len(ids) != len(x)
    ):
        raise ValueError("invalid retrieval dimensions")
    return np.einsum("id,ikd->ik", unit(x), bank[ids])


def auc(sim, query_y, bank_y):
    """Within one query compare every same-order and opposite-order candidate."""
    if (
        sim.shape != bank_y.shape
        or len(sim) != len(query_y)
        or not np.isfinite(sim).all()
    ):
        raise ValueError("query / candidate mismatch")
    result = []
    for i in range(0, len(sim), 256):
        a = slice(i, i + 256)
        z = sim[a]
        t = bank_y[a] * query_y[a, None]
        valid = (t[:, :, None] > 0) & (t[:, None, :] < 0)
        sign = np.sign(z[:, :, None] - z[:, None, :])
        n = valid.sum((1, 2))
        result.append(
            np.where(
                n > 0, 0.5 + 0.5 * (valid * sign).sum((1, 2)) / np.maximum(n, 1), np.nan
            )
        )
    return np.concatenate(result)


def ridge(x, y, weights):
    """Weighted affine ridge, unpenalized intercept, closed-form dual."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if not (
        x.ndim == y.ndim == 2
        and len(x) == len(y)
        and w.shape == (len(x),)
        and (w > 0).all()
    ):
        raise ValueError("bad ridge design")
    w = w / w.sum()
    mx = w @ x
    my = w @ y
    d = np.sqrt(w[:, None])
    a = d * (x - mx)
    b = d * (y - my)
    gram = a @ a.T
    penalty = REG * np.trace(gram) / len(x)
    if not penalty > 0:
        raise ValueError("no variation in probe input")
    gram.flat[:: len(gram) + 1] += penalty
    dual = np.linalg.solve(gram, b)
    coef = a.T @ dual
    residual = np.linalg.norm(gram @ dual - b) / max(np.linalg.norm(b), 1e-12)
    if not np.isfinite(coef).all() or not residual < 1e-8:
        raise ArithmeticError("ridge solution")
    return np.vstack((coef, my - mx @ coef)), float(residual)


def fit_probes(x, y, groups, price_levels):
    # Natural calibration examples only. Independent of any frozen reading weights.
    keep = groups.any(1)
    if not (groups.sum(0) > 0).all():
        raise ValueError("missing calibration cell")
    weights = (groups[keep] / groups.sum(0)).sum(1)
    z = y[keep].astype("f8")
    perm = np.random.default_rng(SEED)
    # Permute feature rows, not the labels within each constant-label cell.
    o, err1 = ridge(x[keep], z[:, None], weights)
    null, err0 = ridge(x[keep][perm.permutation(len(z))], z[:, None], weights)
    lv, err2 = ridge(x, price_levels, np.ones(len(x)))
    return np.column_stack((o, null, lv)), max(err1, err2, err0)


def apply_probe(x, w):
    s = np.asarray(x, dtype=np.float64) @ w[:-1] + w[-1]
    if not np.isfinite(s).all() or s.shape != (len(x), 10):
        raise ValueError("invalid probe scores")
    return s
