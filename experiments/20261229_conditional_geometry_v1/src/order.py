"""Feature computation has no access to question answers. Labels only join at scoring."""

import hashlib

import numpy as np


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def visit(x):
    # For tied price levels every tied rank receives the mean timestamp.
    m = x.shape[-1]
    flat = x.reshape(-1, m)
    idx = np.argsort(flat, axis=1, kind="stable")
    prices = np.take_along_axis(flat, idx, axis=1)
    starts = np.ones_like(prices, dtype=bool)
    starts[:, 1:] = prices[:, 1:] != prices[:, :-1]
    g = np.cumsum(starts.ravel()) - 1
    avg = np.bincount(g, weights=idx.ravel()) / np.bincount(g)
    return avg[g].reshape(x.shape) - (m - 1) / 2


def fields(x, n):
    m = n // 2
    a = x[:, -n:].reshape(len(x), 2, m, 4)
    p = a.mean(-1)
    odd = p - p[..., ::-1]
    u = unit(odd)
    ramp = u @ unit(np.linspace(-1, 1, m))
    # Give the other statistic exactly the same four-price information.
    size = m // 4
    change = p[..., -size:].mean(-1) - p[..., :size].mean(-1)
    net = a[..., -1, 3] - a[..., 0, 0]
    close = a[..., 3]
    sigma = np.linalg.norm(np.diff(close, axis=-1), axis=-1)
    gap = np.abs(a[..., 1:, 0] - a[..., :-1, 3]).sum(-1)
    span = a[..., 1].max(-1) - a[..., 2].min(-1)
    div = np.maximum(span, 1e-12)
    nuisance = np.concatenate(
        [ramp, change / div, net / div, sigma / div, gap / div], -1
    )
    sign = np.sign(np.concatenate([ramp, change, net], 1))
    code = ((sign + 1) @ (3 ** np.arange(6))).astype("i4")
    body = (a[..., 0] + a[..., 3]) / 2
    v = visit(body)
    # Difference between mean visit times for the upper and lower k ranks.
    t = v[..., ::-1] - v
    tail = np.cumsum(t[..., : m // 2], axis=-1) / np.arange(1, m // 2 + 1)
    return dict(
        old=u,
        level=unit(v),
        nested=unit(tail[..., 1:]),
        ramp=ramp.prod(-1),
        quarter=np.sign(change).prod(-1),
        net=np.sign(net).prod(-1),
        continuous=nuisance,
    ), code


def fact(x, n, body=False):
    price = x[:, -n:].reshape(len(x), 2, n // 2, 4)
    hi, lo = price[..., 1], price[..., 2]
    if body:
        hi = lo = (price[..., 0] + price[..., 3]) / 2

    def when(v):
        mask = v == v.max(-1, keepdims=True)
        return (mask @ np.arange(v.shape[-1], dtype=float)) / mask.sum(-1)

    return np.sign(when(-lo) - when(hi)).prod(-1)


def arms(x, n):
    features, code = fields(x, n)
    features["body_only"] = fact(x, n, True)
    return features, code


def groups(pool, codes, fact, gen, ok):
    # Grouping affects diagnostic coverage only. Never presented as ordered pairs to the scorer.
    rows = []
    for code in np.unique(codes[pool]):
        z = pool[codes[pool] == code]
        left = gen.permutation(z[fact[z] > 0])
        right = gen.permutation(z[fact[z] < 0])
        available = np.ones(len(right), bool)
        for i in left:
            use = np.flatnonzero(available)
            if not len(use):
                break
            b = use[ok(i, right[use])]
            if len(b):
                rows.append((i, right[b[0]]))
                available[b[0]] = False
    return gen.permutation(np.array(rows, dtype=int).reshape(-1, 2))


def crossed(code, y, seed, calendar=None):
    rng = np.random.default_rng(seed)
    if calendar is None:
        early, late = np.split(np.arange(len(y)), 2)
    else:
        p, a, b = calendar
        cut = np.sort(a)[len(y) // 2]
        early = np.flatnonzero(b < cut)
        late = np.flatnonzero(a >= cut)

    def ok(i, j):
        if calendar is None:
            return np.ones(j.shape, bool)
        return (p[j] != p[i]) & ((b[i] < a[j]) | (b[j] < a[i]))

    def pairs(pool):
        return groups(pool, code, y, rng, ok)

    qs = pairs(late)
    cs = pairs(early)
    rows = []
    avail = np.ones(len(cs), bool)
    for q in qs:
        ix = np.flatnonzero(avail)
        if not len(ix):
            break
        use = ix[(ok(q[0], cs[ix]) & ok(q[1], cs[ix])).all(-1)]
        if len(use):
            rows.append([*q, *cs[use[0]]])
            avail[use[0]] = False
    ids = np.asarray(rows, int).reshape(-1, 2, 2)
    ids = np.take_along_axis(ids, rng.random(ids.shape).argsort(-1), axis=-1).reshape(
        -1, 4
    )
    assert np.unique(ids).size == ids.size
    i, j, k, last = ids.T
    assert np.all(
        (code[i] == code[j])
        & (code[k] == code[last])
        & (y[i] * y[j] == -1)
        & (y[k] * y[last] == -1)
    )
    if calendar is not None:
        assert np.all(b[ids[:, 2:]].max(1) < a[ids[:, :2]].min(1))
        assert all(ok(t, u).all() for i, t in enumerate(ids.T) for u in ids.T[:i])
    return ids


def dot(x, y):
    return (x * y).sum(-1)


def score(f, i, j):
    d = {k: dot(f[k][i], f[k][j]).prod(-1) for k in ("old", "level", "nested")}
    for k in ("ramp", "quarter", "net", "body_only"):
        d[k] = f[k][i] * f[k][j]
    d["drop"] = d["old"] - d["ramp"]
    d["continuous"] = -np.square(f["continuous"][i] - f["continuous"][j]).sum(-1)
    for k, (query, candidate) in f.get("records", {}).items():
        d[k] = dot(query[i], candidate[j])
    return d


def answer(f, ids):
    i = ids[:, :-2]
    j, k = ids[:, [-2]], ids[:, [-1]]
    first = score(f, i, j)
    second = score(f, i, k)
    return {name: v - second[name] for name, v in first.items()}


def grade(f, y, ids, calendar=None):
    stats = dict(
        n=len(ids), sha=hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest()
    )
    if not len(ids):
        return stats
    margins = answer(f, ids)
    truth = y[ids[:, :-2]] * y[ids[:, [-2]]]
    stats["scores"] = {}
    if calendar is not None:
        product, start, end = calendar
        blocks = end // (28 * 1440)
        stats.update(
            products=len(np.unique(product[ids[:, :-2]])),
            blocks=len(np.unique(blocks[ids[:, :-2]])),
        )
    for name, m in margins.items():
        assert np.isfinite(m).all()
        hit = (np.sign(m * truth) + 1) / 2
        result = dict(
            single=hit.mean(),
            both=(hit == 1).all(1).mean(),
            wrong=(hit == 0).all(1).mean(),
            ties=(hit == 0.5).mean(),
        )
        if ids.shape[1] == 4:
            if name in ("ramp", "net", "quarter"):
                assert result["single"] == 0.5 and result["both"] == 0
            if calendar is not None:
                for tag, key in [("product", product), ("block", blocks)]:
                    values = key[ids]
                    result[tag] = {
                        str(c): hit[(values != c).all(1)].mean()
                        for c in np.unique(key)
                        if ((values != c).all(1)).any()
                    }
        stats["scores"][name] = result
    return stats


def legacy(calendar, feat, y):
    product, start, end = calendar
    base = (
        np.random.default_rng(17117)
        .permutation(len(y))[: len(y) // 3 * 3]
        .reshape(-1, 3)
    )
    ids = np.take_along_axis(base, np.argsort(-end[base], axis=1), axis=1)
    p = np.sort(product[ids], axis=1)
    i, j, k = ids.T
    keep = (
        (p[:, 0] != p[:, 1])
        & (p[:, 1] != p[:, 2])
        & (start[i] > end[j])
        & (start[j] > end[k])
        & (y[i] != 0)
        & (y[j] * y[k] < 0)
    )
    net = feat["net"]
    codes = feat["continuous"][:, 4:6]
    same = (np.sign(codes[j]) == np.sign(codes[k])).all(1)
    adverse = (net[i] * (net[j] - net[k]) * y[i] * y[j]) < 0
    return {
        name: grade(feat, y, ids[keep & mask])
        for name, mask in [("same", same), ("adverse", adverse)]
    }


def describe(rows):
    if any(not row["n"] for row in rows):
        return {"support": False}
    summary = {
        "support": all(
            row["n"] >= 60
            and row.get("products", 6) >= 6
            and row.get("blocks", 12) >= 12
            for row in rows
        ),
        "scores": {},
    }
    for name in rows[0]["scores"]:
        scores = [r["scores"][name] for r in rows]
        info = {
            i: np.mean([v[i] for v in scores])
            for i in ("single", "both", "wrong", "ties")
        }
        info["min_span"] = min(v["single"] for v in scores)
        for field in ["product", "block"]:
            keys = set.union(*(set(u.get(field, {})) for u in scores))
            if keys:
                info["leave_one_" + field] = min(
                    np.mean([v[field].get(k, v["single"]) for v in scores])
                    for k in keys
                )
        summary["scores"][name] = info
    return summary
