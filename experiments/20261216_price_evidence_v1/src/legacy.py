import hashlib
from collections import defaultdict
import numpy as np

P = {
    "positions": [255, 256],
    "periods": [1, 5, 15],
    "ends": [512, 513, 639],
    "days": [28, 28, 84],
    "precision": 10000,
    "products_excluded": ["IF", "lh", "OI", "sn", "SA"],
    "primary": 1,
    "expired": 1023,
    "arms": ["first", "current"],
    "seeds": [42, 43],
    "pca_parents": 512,
    "batch": 64,
    "shift": 32,
    "ridge": 0.01,
    "rounds": 3000,
    "random_seed": 1616556,
    "cap_gib": 8,
    "rules": {
        "collision": 0.1,
        "recovered": 0.99,
        "poor": 0.65,
        "strong": 0.8,
        "gap": 0.15,
        "advantage": 0.1,
        "tolerance": 0.05,
    },
    "updates": 0,
}


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def timeline(runs, bars, p, part):
    if part not in ["train", "development", "calibration"]:
        raise ValueError("split")
    width = P["days"][P["periods"].index(p)] * 1440
    choices = defaultdict(list)
    count = starts = 0
    for product, contract, period, split, i, n in runs:
        if period != p or split != part or n < 1023:
            continue
        if product in P["products_excluded"]:
            raise ValueError("held market")
        count += n // 1023
        starts += n - 1022
        stamps = bars["m"][i : i + n].astype("i8")
        if np.any(np.diff(stamps) < p):
            raise ValueError("sequence")
        # Require the entire parent including the last bar in the same market block.
        block = stamps // width
        cuts = np.r_[0, np.flatnonzero(np.diff(block)) + 1, n]
        for a, b in zip(cuts, cuts[1:]):
            for k in range(int(a), int(b) - 1022, 1023):
                left = int(stamps[k])
                right = int(stamps[k + 1022]) + p - 1
                if right // width == left // width:
                    choices[product].append((right, left, i + k, k % 4))
    parents = []
    for pr in sorted(choices):
        expiry = -1
        for end, start, row, phase in sorted(choices[pr]):
            if start > expiry:
                parents.append((pr, start // width, row, phase))
                expiry = end
    return parents, dict(segment_count=count, all_starts=starts, parents=len(parents))


def prices(bars, idx):
    v = bars["x"][idx][..., :4]
    scaled = np.rint(v * P["precision"])
    if (
        not np.isfinite(v).all()
        or np.max(np.abs(scaled / P["precision"] - v)) > 1e-7
        or scaled.min() <= 0
        or scaled.max() > 10**12
    ):
        raise ValueError("quote precision")
    return scaled.astype("i8")


def swap(x, field):
    if field not in (1, 2):
        raise ValueError("field")
    variant = x.copy()
    variant[:, :, field] = x[:, ::-1, field]
    o, h, low, c = variant.transpose(2, 0, 1)
    good = ((h >= np.maximum(o, c)) & (low <= np.minimum(o, c)) & (h > low)).all(1)
    return variant, good & (x[:, 0, field] != x[:, 1, field])


def select(bars, parents, field):
    ix = np.array([q[2] for q in parents], dtype="<i8")
    current = prices(bars, ix[:, None] + np.array(P["positions"]) - 1)
    _, ok = swap(current, field)
    i = np.flatnonzero(ok)
    y = np.sign(current[i, 0, field] - current[i, 1, field]).astype(np.int8)
    stats = dict(
        count=len(y),
        parents=len(ix),
        first_larger=int((y > 0).sum()),
        products=len({parents[k][0] for k in i}),
        blocks=len({parents[k][1] for k in i}),
        addresses=digest(ix[i]),
    )
    return dict(
        ix=ix[i],
        phase=np.array([parents[k][3] for k in i]),
        block=np.array([parents[k][1] for k in i]),
        y=y,
    ), stats
