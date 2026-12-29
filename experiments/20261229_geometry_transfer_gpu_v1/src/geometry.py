"""Fixed retrieval space, seven price baselines, retrospective audit descriptors."""

import hashlib
import numpy as np

WIDTHS = (8, 32, 128)
DAYBLOCK = 28 * 24 * 60
LEFT, RIGHT = np.triu_indices(8, 1)


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def bank(a, b):
    p, _, end = a["calendar"]
    q, start, now = b["calendar"]
    assert end.max() < start.min()
    blocks, group = np.unique(now // DAYBLOCK, return_inverse=True)
    by_time = np.unique(end // DAYBLOCK, return_inverse=True)[1] % len(blocks)
    pools = [[] for _ in blocks]
    for k in np.unique(end // DAYBLOCK):
        ids = np.flatnonzero(end // DAYBLOCK == k)
        for prod in np.unique(p[ids]):
            j = ids[p[ids] == prod]
            if len(j) >= 8:
                pools[by_time[j[0]]].append((prod, j))
    rng = np.random.default_rng(189)
    ids = []
    for prod, t in zip(q, group, strict=True):
        options = [x for other, x in pools[t] if other != prod]
        if not options:
            raise ValueError("No cross-product gallery")
        ids.append(rng.choice(options[rng.integers(len(options))], 8, replace=False))
    ids = np.stack(ids)
    assert (np.diff(np.sort(ids, axis=1), axis=1) > 0).all()
    assert (p[ids] != q[:, None]).all() and (p[ids] == p[ids[:, :1]]).all()
    assert ((end[ids] // DAYBLOCK) == (end[ids[:, :1]] // DAYBLOCK)).all()
    assert (by_time[ids] == group[:, None]).all()
    return ids, group


def rank(scores):
    d = scores[:, LEFT] - scores[:, RIGHT]
    assert np.isfinite(d).all()
    return np.where(abs(d) <= 1e-12, 0, np.sign(d)).astype("i1")


def unit(z):
    norm = np.linalg.norm(z, axis=1, keepdims=True)
    return z / np.where(norm == 0, 1, norm)


def match(x, ids, *, cosine):
    v = x.astype("f8").reshape(len(x), -1)
    if cosine:
        v = unit(v)
    u = v[-len(ids) :]
    score = []
    for j in range(0, len(ids), 128):
        a = ids[j : j + 128]
        q = u[j : j + 128, None]
        diff = v[a]
        score.append((diff * q).sum(-1) if cosine else -np.mean((diff - q) ** 2, -1))
    return np.concatenate(score)


def prices(log):
    # Commit price controls before judging a single pair.
    x = log - log[:, :1, :1]
    movement = x[:, :, 1] - x[:, :, 2]
    movement[:, 1:] += np.abs(x[:, 1:, 0] - x[:, :-1, 3])
    scale = movement.mean(1)
    x = (x / np.where(scale > 0, scale, 1)[:, None, None].astype("f4")).astype("f4")
    yield "price", x
    fields = x.copy()
    fields[:, :, 1:] -= x[:, :, :1]
    yield "fields", fields
    del fields
    yield "centered", x - x.mean(1, keepdims=True, dtype="f8")
    yield "steps", np.diff(x, axis=1, prepend=np.zeros_like(x[:, :1]))
    c = x[:, :, 3].astype("f8")
    yield (
        "summary",
        np.stack(
            [
                c[:, -1],
                x[:, :, 1].max(1),
                x[:, :, 2].min(1),
                c.mean(1),
                np.abs(np.diff(c, axis=1)).sum(1) / 512,
            ],
            1,
        ),
    )
    multi = []
    for w in WIDTHS:
        seg = c.reshape(len(c), -1, w)
        for y in [
            seg[:, :, w // 2 :].mean(2) - seg[:, :, : w // 2].mean(2),
            np.diff(seg.mean(2), axis=1),
        ]:
            multi.append(y / np.sqrt(y.shape[1]))
    yield "linear", np.concatenate(multi, axis=1)
    yield "activity", np.sqrt(np.maximum(movement, 0))


def ordinal(c, w):
    # Sum signs in bounded batches, without breaking quote ties.
    inner = []
    across = []
    for k in range(0, len(c), 128):
        b = c[k : k + 128].reshape(-1, 512 // w, w)
        a = b[:, :, :, None]
        d = b[:, :, None, :]
        sign = (a > d).astype("i1") - (a < d)
        inner.append(np.tril(sign, -1).sum((2, 3)) / (w * (w - 1) / 2))
        a = a[:, 1:]
        d = d[:, :-1]
        across.append(((a > d).sum((2, 3)) - (a < d).sum((2, 3))) / (w * w))
    return np.concatenate(inner), np.concatenate(across)


def facts(log):
    v = log[:, :, 1] - log[:, :, 2]
    v[:, 1:] += np.abs(log[:, 1:, 0] - log[:, :-1, 3])
    total = v.sum(1, keepdims=True)
    assert v.min() >= 0
    for w in WIDTHS:
        u = v.reshape(len(v), -1, w).sum(2)
        yield (
            f"activity{w}",
            np.sqrt(
                np.divide(
                    u, total, out=np.full_like(u, 1 / u.shape[1]), where=total > 0
                )
            ),
        )
        inner, across = ordinal(log[:, :, 3], w)
        yield f"within{w}", inner
        yield f"history{w}", across


BASES = ("price", "fields", "centered", "steps", "summary", "linear", "activity")
NETWORKS = ("trained", "initial", "hidden", "hidden_initial")


def itinerary(panel):
    # Only product, address and two timestamps per declared window.
    def meta(name):
        rows = panel.rows[name]
        ix = np.array([t[2] for t in rows], dtype="<i8")
        return dict(
            calendar=(
                np.asarray([r[0] for r in rows]),
                panel.tape[ix, 0],
                panel.tape[ix + 511, 0],
            ),
            index=ix,
        )

    early, q = meta("write"), meta("dev")
    ids, group = bank(early, q)
    counts = np.bincount(group)
    loads = [len(np.unique(ids[group == k])) for k in range(len(counts))]
    assert sum(loads) == len(np.unique(ids))
    snap = dict(
        candidate_offsets=digest(early["index"][ids]),
        query_offsets=digest(q["index"]),
        counts=counts.tolist(),
        loads=loads,
        products=len(set(q["calendar"][0])),
        effective=float(counts.sum() ** 2 / (counts @ counts)),
    )
    return ids, group, snap


def raw_scores(gallery, query, ids):
    # This path is separate from the grading criteria.
    log = np.log(np.concatenate((gallery, query))) * 1e4
    results = {k: match(x, ids, cosine=True) for k, x in prices(log)}
    assert tuple(results) == BASES
    return results
