"""Arithmetic budget of a second look. Only select() chooses where to look."""

import numpy as np
from .identity import CFG

N = CFG["n"]
K = CFG["sections"]
L = N // K
ASK = np.array(CFG["look"]) - 1
SCORE = np.setdiff1d(np.arange(L - 1), ASK)
T = np.arange(1, L + 1) / L
METHODS = CFG["methods"]


def preview(x):
    assert x.shape == (len(x), N, 4)
    blocks = x.reshape(-1, K, L, 4)
    return np.stack(
        [
            blocks[:, :, 0, 0],
            blocks[:, :, :, 1].max(2),
            blocks[:, :, :, 2].min(2),
            blocks[:, :, -1, 3],
        ],
        2,
    )


def attributes(chart):
    o, h, low, c = chart.transpose(2, 0, 1)
    assert ((low <= np.minimum(o, c)) & (h >= np.maximum(o, c))).all()
    spread = h - low
    p = (spread / np.maximum(1, h.max(1) - low.min(1))[:, None]) ** 2
    # Ties at exact quartiles go to the higher bin; the top price stays in bin 3.
    a, b = [np.minimum(3, 4 * (v - low) // np.maximum(1, spread)) for v in [o, c]]
    s = a * 4 + b
    symmetric = np.minimum(s, b * 4 + a)
    rising = (c > o).astype(np.int64)
    bitsets = np.stack([rising[:, np.arange(K) != i] for i in range(K)], axis=1)
    bag = 4 * s + bitsets.sum(-1)
    context = 8 * s + bitsets @ np.array([4, 2, 1])
    return p, dict(local=s, symmetric=symmetric, bag=bag, context=context)


def errors(chart, closes, cols):
    o, h, low, c = chart.transpose(2, 0, 1)
    # Each close is measured relative to the visible open, in local ranges.
    return ((closes - o[..., None]) - (c - o)[..., None] * T[cols]) / np.maximum(
        1, h - low
    )[..., None]


def group(index, y, n, weight=None):
    # Sums by cell on the reference partition only.
    total = np.bincount(index, weights=weight, minlength=n)
    z = y.reshape(len(index), -1)
    if weight is not None:
        z = z * weight[:, None]
    sums = np.zeros((n, z.shape[1]))
    np.add.at(sums, index, z)
    return (sums / np.where(total > 0, total, 1)[:, None]).reshape(
        n, *y.shape[1:]
    ), total


def slopes(e, weight, ids, n):
    u = e[:, ASK]
    v = e[:, SCORE]
    num, _ = group(ids, u[:, :, None] * v[:, None, :], n, weight)
    den, _ = group(ids, u * u, n, weight)
    return np.divide(
        num, den[:, :, None], where=den[:, :, None] > 0, out=np.zeros_like(num)
    )


def improvement(e, b):
    u = e[:, ASK, None]
    v = e[:, None, SCORE]
    return ((2 * v - b * u) * (b * u)).mean(-1)


def reference(chart, closes):
    """Estimate means, response slopes and expected reductions from earlier other products."""
    p, f = attributes(chart)
    p = p.flatten()
    f = {k: v.flatten() for k, v in f.items()}
    s = f["local"]
    d = errors(chart, closes, np.arange(L)).reshape(-1, L)
    mu, count = group(s, d, 16, p)
    e = d - mu[s]
    common = slopes(e, p, np.zeros(len(e), dtype=int), 1)[0]
    beta = slopes(e, p, s, 16)
    beta[count == 0] = common
    gain = improvement(e, beta[s])
    gain0 = improvement(e, common)
    book = {}
    empty = {}
    for key, n in [("local", 16), ("symmetric", 16), ("bag", 64), ("context", 128)]:
        table, mass = group(f[key], gain, n, p)
        empty[key] = int((mass == 0).sum())
        if key == "local":
            table[mass == 0] = np.average(gain0, axis=0, weights=p)
        elif key == "symmetric":
            table[mass == 0] = np.average(gain0, axis=0, weights=p)
        else:
            table[mass == 0] = book["local"][np.arange(n)[mass == 0] // (n // 16)]
        book[key] = table
    fixed = int(np.argmax((gain0 * p[:, None]).reshape(-1, 12).mean(0)))
    site = int(np.argmax(np.average(gain0, axis=0, weights=p)))
    return dict(
        mu=mu, common=common, beta=beta, book=book, site=site, fixed=fixed, empty=empty
    )


def select(chart, ref):
    p, f = attributes(chart)
    ix = p.argmax(1) * len(ASK)
    loc = {}
    for k, v in f.items():
        r = p[:, :, None] * ref["book"][k][v]
        loc[k] = r.reshape(len(p), -1).argmax(1)
    at = ix + ref["site"]
    return dict(
        fixed=np.full(len(p), ref["fixed"]),
        range=at,
        tent=ix + 1,
        choose=loc["local"],
        revise=at,
        both=loc["local"],
        symmetric=loc["symmetric"],
        bag=loc["bag"],
        context=loc["context"],
    )


def retrieve(chart, ref, where, one, method):
    """After selecting the address, the only private input is one observed close per window."""
    j, r = np.divmod(where, len(ASK))
    u = ASK[r]
    rows = np.arange(len(chart))
    col = chart[rows, j]
    o, h, low, c = col.T
    s = attributes(chart)[1]["local"][rows, j]
    delta = ((one - o) - (c - o) * T[u]) / np.maximum(1, h - low) - ref["mu"][s, u]
    if method == "tent":
        t = T[SCORE]
        b = np.minimum(t / 0.5, (1 - t) / 0.5)[None]
    elif method in ("fixed", "range", "choose"):
        b = ref["common"][r]
    else:
        b = ref["beta"][s, r]
    return j, b * delta[:, None]


def evaluate(chart, closes, ref):
    # Freeze all addresses and reduced inputs before constructing outcomes.
    idx = select(chart, ref)
    n = len(chart)
    rows = np.arange(n)
    writes = {}
    for k, where in idx.items():
        j, r = np.divmod(where, len(ASK))
        quote = closes[rows, j, ASK[r]]
        writes[k] = retrieve(chart, ref, where, quote, k)
    p, f = attributes(chart)
    e = errors(chart, closes[:, :, SCORE], SCORE) - ref["mu"][f["local"]][:, :, SCORE]
    base = e**2 * p[:, :, None]
    loss = {"base": base.mean((1, 2))}
    for k, (j, update) in writes.items():
        value = base.copy()
        value[rows, j] = (e[rows, j] - update) ** 2 * p[rows, j, None]
        loss[k] = value.mean((1, 2))
    # Diagnostic lower bound under the same local reader, infeasible at selection time.
    all_e = errors(chart, closes, np.arange(L)) - ref["mu"][f["local"]]
    g = improvement(all_e.reshape(-1, L), ref["beta"][f["local"].flatten()])
    best = (g.reshape(n, K, -1) * p[:, :, None]).reshape(n, -1).max(1)
    loss["oracle"] = loss["base"] - best / K
    out = np.column_stack([loss[k] for k in METHODS + ["oracle"]])
    assert np.isfinite(out).all() and out.min() > -1e-12
    for k in ("revise", "both", "symmetric", "bag", "context"):
        assert (loss[k] + 1e-12 >= loss["oracle"]).all()
    return out, idx
