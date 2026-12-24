"""Questions and matching run only after all representations of a period are fixed."""

import numpy as np

from .codec import N, NAMES
from .identity import CFG


def order(ohlc):
    # Only score windows with unambiguous order, including ties within an extreme.
    t = np.arange(ohlc.shape[1])
    hi, lo = ohlc[:, :, 1], ohlc[:, :, 2]
    high = hi == hi.max(1, keepdims=True)
    low = lo == lo.min(1, keepdims=True)
    last_h, last_l = (t * high).max(1), (t * low).max(1)
    sign = (last_l < high.argmax(1)).astype(int) - (last_h < low.argmax(1))
    return sign, high, low


def mark(raw, pred):
    sign, high, low = order(raw)
    h = pred[:, :, 1].argmax(1)
    lower = pred[:, :, 2].argmin(1)
    success = (np.sign(h - lower) == sign) & (sign != 0)
    near = abs(np.arange(raw.shape[1])[None, :] - h[:, None]) <= raw.shape[1] // 8
    found = (near & high).any(1)
    near = abs(np.arange(raw.shape[1])[None, :] - lower[:, None]) <= raw.shape[1] // 8
    return success, success & found & (near & low).any(1)


def bins(x, slot):
    low = x[:, :, 2].min(1)
    start = x[:, 0, 0]
    w = (x[:, :, 1].max(1) - low).clip(min=1)
    a = (8 * (start - low) // w).clip(0, 7)
    b = (8 * (x[:, -1, 3] - low) // w).clip(0, 7)
    m = np.floor(2 * np.log2(w / start)).astype(int)
    return np.column_stack((slot, a, b, m))


def match(keys, sign, clock):
    # No replacement. Within bins sort by ending time then original window id.
    order = np.argsort(clock, kind="stable")
    groups = {}
    for i in order:
        if sign[i]:
            v = groups.setdefault(tuple(keys[i]), ([], []))
            v[int(sign[i] > 0)].append(i)
    pairs = [(a, b) for lower, r in groups.values() for a, b in zip(lower, r)]
    pair = np.array(pairs, dtype=int).reshape(-1, 2)
    assert np.unique(pair).size == pair.size
    a, b = pair.T
    assert (keys[a] == keys[b]).all() and (sign[a] == -1).all() and (sign[b] == 1).all()
    return pair


def summary(groups, values):
    key, idx, count = np.unique(groups, return_inverse=True, return_counts=True)
    assert len(values) == len(idx) and count.sum() == len(idx)
    table = np.column_stack([np.bincount(idx, weights=v) for v in values.T])
    return dict(
        n=len(groups),
        effective=float(count.sum()) ** 2 / float(count @ count) if len(key) else 0.0,
        by_block=np.column_stack((key, count, table)).tolist(),
        means=dict(zip(NAMES, values.mean(0).tolist())) if len(key) else {},
    )


def compare(record, ref, ratio):
    if not record["n"]:
        return None
    block = np.array(record["by_block"])
    i, j = NAMES.index("shared") + 2, NAMES.index(ref) + 2
    draw = np.random.default_rng(CFG["seed"]).integers(
        len(block), size=(CFG["draws"], len(block))
    )

    def delta(x):
        if ratio:
            return 1 - x[..., i] / x[..., j]
        return (x[..., i] - x[..., j]) / x[..., 1]

    dist = delta(block[draw].sum(1))
    return dict(
        mean=float(delta(block.sum(0))),
        ci=np.quantile(dist, [0.025, 0.975]).tolist(),
        years=[
            float(delta(block[(block[:, 0] // 100) == k].sum(0)))
            for k in (0, 1)
            if ((block[:, 0] // 100) == k).any()
        ],
    )


def scored(record, ratio=False):
    record["vs"] = {
        k: compare(record, k, ratio)
        for k in ("fixed", "uniform", "motion", "kernel", "diagonal", "adaptive")
    }
    return record


def positions(size, length):
    assert length in (64, 128, N)
    if length == N:
        return np.zeros((size, 1), dtype=int)
    phase = np.random.default_rng(CFG["seed"] + length).integers(
        0, length + 1, size=(size, 1)
    )
    return phase + np.arange(N // length - 1)[None, :] * length


def snippets(x, pos, length):
    span = pos[:, :, None] + np.arange(length)
    return x.reshape(-1, N, 4)[np.arange(len(pos))[:, None, None], span].reshape(
        -1, length, 4
    )


def ask(raw, outputs, slot, clock, length):
    pos = positions(len(raw), length)
    mul = pos.shape[1]
    x = snippets(raw, pos, length)
    group = np.repeat(slot, mul)
    keys = bins(x, group)
    sign = order(x)[0]
    pairs = match(keys, sign, np.repeat(clock, mul))
    orient, joint = (
        np.column_stack(v)
        for v in zip(*(mark(x, snippets(outputs[k], pos, length)) for k in NAMES))
    )
    ok = sign != 0
    paired = joint[pairs].mean(1)
    blocks = group[pairs[:, 0]]
    record = dict(
        n=len(x),
        unambiguous=int(ok.sum()),
        pairs=len(pairs),
        natural_order=summary(group[ok], orient[ok]),
        natural_joint=scored(summary(group[ok], joint[ok])),
        paired_order=summary(blocks, orient[pairs].mean(1)),
        paired_joint=scored(summary(blocks, paired)),
        both=summary(blocks, joint[pairs].all(1)),
    )
    return record, pairs, paired, pos


def verdict(q):
    fine = all(
        z["mismatches"] == 0 and z["direct_leak"] < 1.0e-5 for z in q["fine"].values()
    )
    m = q["questions"][str(CFG["question"])]["paired_joint"]
    m2 = q["questions"]["128"]["paired_joint"]
    p = q["price"]
    f = q["questions"]["512"]["natural_joint"]
    support = (
        min(m["n"], m2["n"]) >= CFG["min_pairs"]
        and min(m["effective"], m2["effective"], p["effective"], f["effective"])
        >= CFG["min_groups"]
    )

    def good(z, threshold):
        return bool(
            z
            and z["ci"][0] > 0
            and z["mean"] >= threshold
            and len(z["years"]) == 2
            and min(z["years"]) > 0
        )

    picture = all(good(p["vs"][k], CFG["shape_floor"]) for k in ("fixed", "uniform"))
    query = all(good(m["vs"][k], CFG["question_floor"]) for k in ("fixed", "uniform"))
    mid = all(good(m2["vs"][k], CFG["question_floor"]) for k in ("fixed", "uniform"))
    direction = good(q["capture"]["vs"]["fixed"], 0.0)
    guard = f["vs"]["fixed"]
    full = bool(
        guard
        and guard["ci"][0] > -CFG["full_guard"]
        and p["tail"]["shared"] <= 1.02 * p["tail"]["fixed"]
    )
    return dict(
        price=fine,
        support=support,
        picture=picture,
        short=query,
        medium=mid,
        direction=direction,
        full=full,
        all_pass=all([fine, support, picture, query, mid, direction, full]),
    )
