"""CPU-only reconstruction of historical price labels and matched episodes."""

import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(p):
    return json.loads(p.read_text())


P = read(ROOT / "configs/protocol.json")
B = read(ROOT / "configs/binding.json")


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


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


def addresses(catalog, bars, per, part):
    if part not in ("calibration", "development"):
        raise ValueError()
    days = 84 if per == 15 else 28
    rows = []
    for prod, contract, p, split, start, n in catalog:
        if split != part or p != per:
            continue
        if prod in {"lh", "IF", "sn", "SA", "OI"}:
            raise ValueError("Wrong split")
        for i in range(start, start + n - 512, 513):
            a, b = int(bars[i]["m"]), int(bars[i + 512]["m"])
            if a // (1440 * days) == b // (1440 * days):
                rows.append((a, b, prod, i))
    selected = []
    last = {}
    for a, b, prod, i in sorted(rows):
        if a <= last.get(prod, -1):
            continue
        last[prod] = b
        selected.append((prod, a // (1440 * days), i, a, b))
    return selected


def panel(cache):
    for k, h in B["cache"].items():
        if sha(cache / k) != h:
            raise ValueError("market identity")
    runs = read(cache / "catalog.json")["runs"]
    bars = np.memmap(
        cache / "bars.bin", mode="r", dtype=[("m", "<i4"), ("x", "<f8", 7)]
    )
    result = []
    for k in ["calibration", "development"]:
        seq = addresses(runs, bars, 1, k)
        offset = np.array([s[2] for s in seq], dtype="<i8")
        if dict(count=len(seq), offsets=digest(offset)) != B["panels"][k + "1"]:
            raise ValueError("panel offsets")
        prod = np.array([row[0] for row in seq])
        names, ids = np.unique(prod, return_inverse=True)
        block = np.array([row[1] for row in seq])
        seed = B["retrieval"]["draw_seed"] + 1 + 100 * int(k == "calibration")
        starts = np.random.default_rng(seed).integers(0, 407, len(seq))
        data = dict(
            product=prod,
            idx=ids,
            names=names,
            offset=offset,
            block=block,
            starts=starts,
        )
        if set(names) & set(B["holdout"]):
            raise ValueError("held out")
        quotes = bars["x"][offset[:, None] + np.arange(1, 513), :4] * 10000.0
        if not np.isfinite(quotes).all() or abs(quotes - quotes.round()).max() > 1e-5:
            raise ValueError("price")
        q = quotes.round().astype("i8")
        for name, v in [
            ("whole", q),
            (
                "address",
                q[np.arange(len(q))[:, None], starts[:, None] + np.arange(106)],
            ),
        ]:
            data[name] = (questions(v), groups(v, ids, block)[0])
        result.append(data)
    if not np.array_equal(result[0]["names"], result[1]["names"]):
        raise ValueError("products")
    return result


def matched_draw(y, bucket, keep, rng):
    pairs = []
    for s in np.unique(bucket[keep]):
        eligible = keep & (bucket == s)
        a, b = [
            rng.permutation(np.flatnonzero(eligible & (y == label)))
            for label in [-1, 1]
        ]
        pairs.extend(zip(a, b))
    if len(pairs) < P["shots"]:
        raise ValueError("support unavailable")
    draw = np.array(pairs, dtype="<i8")[
        rng.choice(len(pairs), P["shots"], replace=False)
    ]
    return draw.T, len(pairs)


def strata(y, bucket, block):
    # Balance the two classes within each product, direction, volatility and time cell.
    pairs, ii = np.unique(np.column_stack([block, bucket]), axis=0, return_inverse=True)
    neg = np.bincount(ii, weights=(y == -1), minlength=len(pairs))
    pos = np.bincount(ii, weights=(y == 1), minlength=len(pairs))
    n = np.minimum(neg, pos)
    weights = (
        np.where(
            y == 1,
            n[ii] / np.maximum(pos[ii], 1),
            np.where(y == -1, n[ii] / np.maximum(neg[ii], 1), 0.0),
        )
        / 2.0
    )
    return weights, int(n.sum()), int((n > 0).sum())


def prepare(cal, dev):
    plan = {}
    receipt = {}
    keep = ~np.isin(cal["block"], dev["block"])
    blocks, bids = np.unique(dev["block"], return_inverse=True)
    if len(blocks) != P["blocks"]:
        raise ValueError("time blocks")
    receipt.update(
        calibration=int(keep.sum()),
        removed=int((~keep).sum()),
        development=len(bids),
        blocks=blocks.tolist(),
    )
    for scope in ("whole", "address"):
        cy, cb = cal[scope]
        dy, db = dev[scope]
        info = {}
        schedule = []
        for j, field in enumerate(P["fields"]):
            rng = np.random.default_rng(P["seed"] + j + 10 * int(scope == "address"))
            y = dy[:, j]
            draws = []
            available = []
            for role in (0, 1):
                valid = keep & (cal["idx"] % 2 == role)
                picks = [
                    matched_draw(cy[:, j], cb, valid, rng) for _ in range(P["draws"])
                ]
                rows = np.stack([v[0] for v in picks])
                if (
                    not (cy[rows, j] == np.array([-1, 1])[None, :, None]).all()
                    or (cb[rows[:, 0]] != cb[rows[:, 1]]).any()
                    or not valid[rows].all()
                    or any(len(np.unique(x)) != 2 * P["shots"] for x in rows)
                ):
                    raise ValueError("unpaired support")
                query = np.flatnonzero(dev["idx"] % 2 != role)
                if (
                    np.intersect1d(dev["product"][query], cal["product"][rows]).size
                    or np.intersect1d(dev["block"][query], cal["block"][rows]).size
                ):
                    raise ValueError("shared product or time")
                draws.append((rows, query))
                available.append(picks[0][1])
            w, pairs, cells = strata(y, db, bids)
            supported = len(np.unique(bids[w > 0]))
            if (
                min(available) < P["minimum_support"]
                or pairs < P["minimum_pairs"]
                or supported < P["minimum_blocks"]
            ):
                raise ValueError("insufficient coverage")
            info[field] = dict(
                class_counts=np.bincount(y + 1, minlength=3).tolist(),
                windows=int((w > 0).sum()),
                pair_weight=pairs,
                cells=cells,
                blocks=supported,
                possible_support=available,
                draw_sha=digest(np.stack([u for u, _ in draws])),
                truth_sha=digest(y.astype("<i8")),
                strata_sha=digest(db.astype("<i8")),
            )
            schedule.append((y, bids, w, draws))
        receipt[scope] = info
        plan[scope] = schedule
    return plan, receipt
