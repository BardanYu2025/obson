"""Fairly paired exposure and immutable scoring addresses."""

from collections import defaultdict

import numpy as np

from .identity import CFG
from .relative import relative

P = dict(days=CFG["block_days"])


def timeline(runs, bars, part, length):
    if part not in ("train", "development"):
        raise ValueError(part)
    lookup = defaultdict(list)
    for pr, code, p, split, offset, n in runs:
        if split != part or p != 1 or n < length:
            continue
        if pr in ("lh", "IF", "sn", "OI", "SA"):
            raise ValueError("held product")
        lookup[pr].append(
            (
                int(bars["m"][offset]),
                int(bars["m"][offset + n - 1]),
                code,
                offset,
                n,
            )
        )
    out = []
    for pr in sorted(lookup):
        choices = []
        entries = sorted(lookup[pr])
        for i, (start, end, ca, ia, na) in enumerate(entries):
            for begin, finish, cb, ib, nb in entries[i + 1 :]:
                if begin > end:
                    break
                if ca == cb:
                    continue
                a = bars["m"][ia : ia + na]
                b = bars["m"][ib : ib + nb]
                # A run is continuous in BOTH local clocks, and inside the same 28-day block.
                t, x, y = np.intersect1d(a, b, assume_unique=True, return_indices=True)
                if len(t) < length:
                    continue
                block = t // (P["days"] * 1440)
                cuts = (
                    np.flatnonzero(
                        (np.diff(x) != 1) | (np.diff(y) != 1) | (np.diff(block) != 0)
                    )
                    + 1
                )
                for u, v in zip(np.r_[0, cuts], np.r_[cuts, len(t)], strict=True):
                    for k in range(u, v - length + 1, length):
                        choices.append(
                            (
                                int(t[k + length - 1]),
                                int(t[k]),
                                ca,
                                cb,
                                int(ia + x[k]),
                                int(ib + y[k]),
                                int(block[k]),
                            )
                        )
        last = -1
        for end, start, ca, cb, ia, ib, block in sorted(choices):
            if start <= last:
                continue
            if not np.array_equal(
                bars["m"][ia : ia + length], bars["m"][ib : ib + length]
            ):
                raise ValueError("clock")
            out.append((pr, ca, cb, ia, ib, start, end, block))
            last = end
    return out


def singles(runs, bars, part, n):
    hits = defaultdict(list)
    for pr, ct, p, split, ix, total in runs:
        if split != part or p != 1:
            continue
        if pr in {"lh", "IF", "sn", "SA", "OI"}:
            raise ValueError("held")
        for j in range(ix, ix + total - n + 1, n):
            a, b = int(bars["m"][j]), int(bars["m"][j + n - 1])
            if a // 40320 == b // 40320:
                hits[pr].append((b, a, j))
    addresses = []
    for pr in sorted(hits):
        last = -1
        for b, a, j in sorted(hits[pr]):
            if a > last:
                addresses.append((pr, j))
                last = b
    return addresses


def cycle(training, rng, b, uses):
    # Each product covers all of its eligible pairs before optional extra draws.
    prod = np.unique(training[:, 2])
    jobs = {}
    for pr in prod:
        pool = np.flatnonzero(training[:, 2] == pr)
        keys, counts = np.unique(training[pool, 3], return_counts=True)
        if len(keys) < b:
            raise ValueError("need distinct time blocks")
        jobs[pr] = max(int(counts.max()), (len(pool) + b - 1) // b)
    steps = sum(jobs.values())
    order = np.repeat(prod, list(jobs.values()))
    rng.shuffle(order)
    row = np.empty((steps, b), np.int64)
    for pr in prod:
        ids = np.flatnonzero(training[:, 2] == pr)
        keys = np.unique(training[ids, 3])
        bags = [ids[training[ids, 3] == u] for u in keys]
        remaining = [list(rng.permutation(k)) for k in bags]
        for i in np.flatnonzero(order == pr):
            n = np.array([len(t) for t in remaining])
            # Process the fullest remaining buckets first. Randomize ties.
            cost = np.array([uses[q].min() for q in bags])
            take = np.lexsort((rng.random(len(n)), cost, -n))[:b]
            rng.shuffle(take)
            for col, k in enumerate(take):
                bag = bags[k]
                parent = (
                    remaining[k].pop()
                    if remaining[k]
                    else rng.choice(bag[uses[bag] == uses[bag].min()])
                )
                row[i, col] = parent
                uses[parent] += 1
        if any(remaining):
            raise RuntimeError("incomplete product coverage")
    if not np.array_equal(np.unique(row), np.arange(len(training))):
        raise ValueError("coverage")
    if (np.diff(np.sort(training[row, 3], axis=1), axis=1) == 0).any() or (
        np.ptp(training[row, 2], axis=1) != 0
    ).any():
        raise ValueError("batch mixture")
    return row


def exposure(training, seed, steps, b):
    rng = np.random.default_rng(seed + 38001)
    uses = np.zeros(len(training), dtype="i8")
    # v1 consumed all eight epochs before drawing the first role and mask.
    # Preserve that RNG boundary exactly, then keep sampling with the same usage counts.
    anchor, rem = divmod(CFG["reference_step"], CFG["per_epoch"])
    if rem or not 0 < anchor < CFG["epochs"]:
        raise ValueError("old budget must fall on an interior epoch")
    prefix = np.concatenate([cycle(training, rng, b, uses) for _ in range(anchor)])
    side = rng.integers(0, 2, size=len(training), dtype=np.uint8)
    first_mask = rng.integers(0, 2, size=(*prefix.shape, 64), dtype=np.uint8)
    suffix = np.concatenate(
        [cycle(training, rng, b, uses) for _ in range(CFG["epochs"] - anchor)]
    )
    row = np.concatenate((prefix, suffix))
    if (
        len(row) != steps
        or steps != CFG["per_epoch"] * CFG["epochs"]
        or (uses == 0).any()
    ):
        raise ValueError("cycle budget")
    # Alternate contract roles for every reappearance of a given pair.
    role = np.empty(row.shape, dtype=np.uint8)
    for i, ids in enumerate(row):
        role[i] = side[ids]
        side[ids] ^= 1
    tail_mask = rng.integers(0, 2, size=(*suffix.shape, 64), dtype=np.uint8)
    mask = np.concatenate((first_mask, tail_mask))
    return row, role, mask


def quote(bars, ids, n):
    return bars["x"][np.asarray(ids)[:, None] + np.arange(n), :4]


def scales(bars, rows, count):
    # One market-specific log-bp unit, frozen on training singletons only.
    samples = []
    for k in range(0, len(rows), 384):
        price = quote(bars, rows[k : k + 384, 0] + 1, 512)
        samples.extend((10000 * np.log(price[:, :, 1] / price[:, :, 2])).mean(1))
    samples = np.asarray(samples)
    result = np.array([np.median(samples[rows[:, 2] == j]) for j in range(count)])
    if not np.isfinite(result).all() or result.min() <= 0:
        raise ValueError("invalid training scale")
    return result


def design(runs, bars):
    names = sorted({v[0] for v in runs if v[3] == "train" and v[2] == 1})

    def single(part, n):
        return np.asarray(
            [
                (i, -1, names.index(p), int(bars["m"][i]) // 40320)
                for p, i in singles(runs, bars, part, n)
            ],
            dtype=np.int64,
        )

    def twin(part):
        return np.asarray(
            [
                (i, j, names.index(p), t)
                for p, _, _, i, j, _, _, t in timeline(runs, bars, part, 513)
            ],
            dtype=np.int64,
        )

    train = single("train", 513)
    pairs = twin("train")
    products = {
        k
        for k in np.unique(pairs[:, 2])
        if len(np.unique(pairs[pairs[:, 2] == k, 3])) >= CFG["batch"]
    }
    p = dict(
        names=np.array(names),
        training=pairs[np.isin(pairs[:, 2], sorted(products))],
        calibration=single("calibration", 513),
        single=single("development", 513),
        opposite=twin("development"),
        turn=single("development", 575),
        turnpairs=single("development", 576),
        scale=scales(bars, train, len(names)),
    )
    if len(p["calibration"]) <= CFG["width"] or len(train) != 32771:
        raise ValueError("calibration or train eligibility")
    for key, n in CFG["address_counts"].items():
        if len(p[key]) != n:
            raise ValueError(f"{key} count {len(p[key])} expected {n}")
    rng = np.random.default_rng(CFG["monitor_seed"])
    # Train fit probes use windows that are actually presented, with the same address convention.
    ix = rng.permutation(len(p["training"]))[: CFG["monitor_windows"]]
    p["fit"] = p["training"][ix].copy()
    for seed in CFG["seeds"]:
        for label, a in zip(
            ("index", "role", "mask"),
            exposure(p["training"], seed, CFG["steps"], CFG["batch"]),
            strict=True,
        ):
            p[label + str(seed)] = a
    # Avoid platform differences in the last bit of log. All model inputs use this table.
    p["scale"] = p["scale"].round(8)
    return p


def allocate(p):
    for seed in CFG["seeds"]:
        rng = np.random.default_rng(seed + CFG["mask_seed"])
        p["split" + str(seed)] = rng.integers(0, 2, (CFG["steps"], 256), dtype="u1")


def raw_batch(bars, p, seed, i):
    # Absolute row numbers, swaps and mask addresses are fixed before training.
    key = str(seed)
    rows = p["training"][p["index" + key][i]]
    role = p["role" + key][i].astype(bool)
    a = np.where(role, rows[:, 1], rows[:, 0])
    b = np.where(role, rows[:, 0], rows[:, 1])
    price = quote(bars, np.r_[a, b], 513)
    aa, bb = np.split(price, 2)
    y = relative(np.concatenate((aa[:, :512], aa[:, 1:], bb[:, 1:])))
    scale = np.tile(p["scale"][rows[:, 2]], 3)
    x = np.asarray(y / scale[:, None, None], dtype=np.float32)
    shown = (p["mask" + key][i, ..., None] == (np.arange(8) // 4)).reshape(
        len(rows), 512
    )
    split = p["split" + key][i, :, None] == np.arange(2)
    left = np.broadcast_to(split.reshape(1, 512), shown.shape).copy()
    return (*np.split(x, 3), shown, left)


def describe(p):
    rows = p["training"]
    out = {
        "counts": {
            k: len(p[k])
            for k in ("calibration", "training", "single", "opposite", "turn")
        },
        "scale_range": [float(p["scale"].min()), float(p["scale"].max())],
        "training_products": sorted(set(p["names"][rows[:, 2]].tolist())),
    }
    for seed in CFG["seeds"]:
        n = np.bincount(p["index" + str(seed)].ravel(), minlength=len(rows))
        out[str(seed)] = dict(
            unique=int((n > 0).sum()),
            uses=int(n.sum()),
            min=int(n.min()),
            max=int(n.max()),
        )
    return out
