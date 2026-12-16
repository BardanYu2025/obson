"""Minute-only train questions, disjoint products and times, no development labels."""

from collections import defaultdict
import numpy as np
from .data import raw, digest, offset_array
from .pool import addresses
from .identity import CFG


def questions(q):
    # Query the same suffix in the second window that will be encoded at train time.
    hi = q[:, :, 1].argmax(1)
    lo = q[:, :, 2].argmin(1)
    c = q[:, :, 3]
    mask = 2 * c > (c.max(1) + c.min(1))[:, None]
    tick = np.arange(1, c.shape[1] + 1)
    longest = (tick - np.maximum.accumulate(tick * ~mask, 1)).max(1)
    count = mask[:, 0].astype(int) + (mask[:, 1:] & ~mask[:, :-1]).sum(1)

    def tails(a, lower, upper):
        return (a >= upper).astype(int) - (a <= lower).astype(int)

    n = c.shape[1]
    return np.column_stack(
        (
            np.sign(lo - hi),
            tails(longest, n // 5, n // 2),
            tails(count, max(1, n // 48), max(4, n // 24)),
        )
    )


def groups(q, prod, block):
    # A pair has one example per polarity, same instrument, net direction
    # and same coarse high/low range band. No period or instrument token.
    sign = np.sign(q[:, -1, 3] - q[:, 0, 0])
    spread = q[:, :, 1].max(1) - q[:, :, 2].min(1)
    band = np.searchsorted([20, 50, 100, 200, 400], (10000 * spread) // q[:, 0, 0])
    bucket = (prod * 3 + 1 + sign) * 6 + band
    fold = 2 * (prod % 2) + block % 2
    return bucket, fold


def pools(y, bucket, fold):
    strata = defaultdict(lambda: [[], []])
    for i in np.flatnonzero(y):
        strata[int(fold[i]), int(bucket[i])][int(y[i] > 0)].append(int(i))
    byfold = [[] for _ in range(4)]
    for (j, _), pair in sorted(strata.items()):
        if min(map(len, pair)):
            byfold[j].append(pair)
    valid = sum(len(v) for group in byfold for pair in group for v in pair)
    return byfold, dict(
        non_neutral=int(np.count_nonzero(y)),
        matchable=valid,
        strata=[len(v) for v in byfold],
    )


def draw(group, rng, used):
    if not group:
        raise ValueError("no matched strata")
    left, right = [], []
    for _ in range(512):
        a, b = group[rng.integers(len(group))]
        m, n = a[rng.integers(len(a))], b[rng.integers(len(b))]
        if m in used or n in used:
            continue
        used.update((m, n))
        left.append(m)
        right.append(n)
        if len(left) == 8:
            return [left, right]
    raise ValueError("insufficient independent matched examples")


def build(seq, bars, steps):
    rng = np.random.default_rng(CFG["schedule_seed"])
    idx = offset_array(seq)
    prod, product = np.unique([v[0] for v in seq], return_inverse=True)
    block = np.asarray([v[1] for v in seq])
    if len(np.unique(idx)) != len(idx):
        raise ValueError("reused candidate")
    latest = {}
    for p, k, _, a, b in seq:
        if a <= latest.get(p, -1) or a // 40320 != k or b // 40320 != k:
            raise ValueError("overlap or split")
        latest[p] = b
    allq = np.empty((len(idx), 512, 4), dtype="i8")
    for i in range(0, len(idx), 512):
        allq[i : i + 512] = np.rint(raw(bars, idx[i : i + 512])[:, 1:] * 10000).astype(
            "i8"
        )
    plan = np.empty((steps, 3, 2, 2, 8), dtype="<i8")
    lens = CFG["lengths"]
    stats = {}
    for pos, n in enumerate(lens):
        if pos >= steps:
            break
        q = allq[:, -n:]
        labels = questions(q)
        bucket, fold = groups(q, product, block)
        impl = [pools(y, bucket, fold) for y in labels.T]
        stats[str(n)] = [p[1] for p in impl]
        for step in range(pos, steps, len(lens)):
            used = set()
            for task, (pool, _) in enumerate(impl):
                j = (step // len(lens) + task + pos) % 4
                for role, f in enumerate([j, 3 - j]):
                    plan[step, task, role] = draw(pool[f], rng, used)
            if len(used) != 96:
                raise ValueError("duplicate")
        rows = plan[pos :: len(lens)]
        for task in range(3):
            z = rows[:, task]
            if not (labels[z, task] == np.array([-1, 1])[None, None, :, None]).all():
                raise ValueError("episode labels")
            if not (bucket[z[:, :, 0]] == bucket[z[:, :, 1]]).all():
                raise ValueError("unmatched classes")
            if not (
                (fold[z[:, 0]] + fold[z[:, 1]] == 3).all()
                and (fold[z] == fold[z[:, :, :1, :1]]).all()
            ):
                raise ValueError("role leakage")
    schedule = idx[plan].reshape(steps, 96).astype("<i8")
    return schedule, dict(
        schedule=digest(schedule),
        candidates=len(idx),
        products=prod.tolist(),
        candidate_sha=digest(idx),
        support=stats,
        distinct=len(np.unique(schedule)),
        draws=int(schedule.size),
        steps=steps,
    )


def schedule(runs, bars):
    return build(
        addresses(runs, bars, CFG["training_period"], "train"), bars, CFG["updates"]
    )
