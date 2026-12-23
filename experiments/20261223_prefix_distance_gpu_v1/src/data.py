"""One-minute real contracts only. Held-out prices never enter selection or scoring."""

import csv
import hashlib
import os
from pathlib import Path

import numpy as np

from .identity import CFG, SOURCE, digest, offline_ticks, read, sha

DAY = 1440
BLOCK = 28 * DAY
N = CFG["n"]


def canonical(r):
    try:
        y = float(r["delivery_year"])
        m = float(r["delivery_month"])
    except (ValueError, TypeError, KeyError):
        return None
    if not (1900 <= y <= 2099 and y.is_integer() and 1 <= m <= 12 and m.is_integer()):
        return None
    ex, pr = r["exchange_id"], r["product_id"]
    if not ex or not pr or not r["instrument_id"].startswith(ex + "." + pr):
        return None
    return f"{ex}.{pr}{int(y):04d}{int(m):02d}"


def ticks(path):
    if sha(path) != SOURCE["metadata_sha"]:
        raise ValueError("Wrong static snapshot")
    with path.open(encoding="utf-8-sig", newline="") as fh:
        rows = {}
        for r in csv.DictReader(fh):
            if r["ins_class"] != "FUTURE":
                continue
            k = canonical(r)
            if k is not None:
                rows.setdefault(k, []).append(r)
    info = {}
    for k, data in rows.items():
        if len(data) != 1 or not data[0]["price_tick"]:
            continue
        v = float(data[0]["price_tick"])
        if v > 0 and np.isfinite(v):
            info[k] = v
    return info


def cache(work):
    hint = Path(os.environ["BABEL_CACHE"])
    folder = hint if (hint / "catalog.json").is_file() else work / "cache"
    if not (folder / "catalog.json").is_file():
        from .prepare import prepare

        prepare(Path(os.environ["BABEL_DATA"]), folder)
    for p, h in SOURCE["cache"].items():
        if sha(folder / p) != h:
            raise ValueError(f"Cache integrity: {folder / p}")
    info = read(folder / "catalog.json")
    if (info["inputs"], info["design"]) != (
        SOURCE["inputs_hash"],
        SOURCE["design_hash"],
    ):
        raise ValueError("Clock or source changed")
    return np.memmap(
        folder / "bars.bin", mode="r", dtype=[("m", "<i4"), ("x", "<f8", 7)]
    ), info["runs"]


def addresses(bars, runs):
    # Fixed grid per contract. Development: one non-overlapping window per product / whole block.
    train = []
    cal = []
    candidates = {}
    for product, contract, period, split, start, count in runs:
        if split not in ("train", "calibration", "development") or period != 1:
            continue
        if product in ("IF", "SA", "lh", "sn", "OI"):
            raise ValueError(product)
        for j in range(start, start + count - N + 1, N):
            a = int(bars["m"][j])
            b = int(bars["m"][j + N - 1])
            block = a // BLOCK
            row = [product, contract, j, block]
            if split == "train":
                train.append(row)
            elif split == "calibration":
                cal.append(row)
            elif b // BLOCK == block:
                key = (block, product)
                if key not in candidates or digest(row) < digest(candidates[key]):
                    candidates[key] = row
    dev = []
    for k in sorted({k for k, _ in candidates}):
        group = [v for (b, p), v in candidates.items() if b == k]
        dev.extend(
            sorted(group, key=lambda r: digest(["subset", r]))[: CFG["eval_per_block"]]
        )
    return train, cal, dev


def raw(bars, rows, n=N):
    ix = np.array([v[2] for v in rows])[:, None] + np.arange(n)
    return bars["x"][ix, :4].copy()


def quotes(bars, rows, info):
    q = raw(bars, rows)
    if not (
        np.isfinite(q).all()
        and (q > 0).all()
        and (q[:, :, 1] >= q.max(-1)).all()
        and (q[:, :, 2] <= q.min(-1)).all()
    ):
        raise ValueError("invalid OHLC")
    tick = np.array([info.get(v[1], 0.0) for v in rows])
    grid = q / np.where(tick > 0, tick, 1)[:, None, None]
    tick[np.abs(grid - np.rint(grid)).max((1, 2)) >= 1e-6] = 0.0
    return q, tick


def weights(rows):
    _, c = np.unique([r[3] for r in rows], return_counts=True)
    return dict(
        windows=len(rows),
        products=len({r[0] for r in rows}),
        blocks=len(c),
        effective=float(c.sum() ** 2 / max(1, c @ c)),
    )


def prepare_data(work):
    bars, runs = cache(work)
    train, cal, dev = addresses(bars, runs)
    if [len(train), len(cal)] != [39681, 1724]:
        raise ValueError("Address count mismatch")
    if any(len(set(r[2] for r in rows)) != len(rows) for rows in (train, cal, dev)):
        raise ValueError("Duplicate window")
    info = offline_ticks() or ticks(
        Path(os.environ["BABEL_DATA"]) / "metadata/futures_symbol_info.csv"
    )
    _, tick = quotes(bars, dev, info)
    support = dict(
        full=weights(dev), tick=weights([r for r, k in zip(dev, tick) if k > 0])
    )
    if not len(dev) or not len(cal):
        raise ValueError("empty scope")
    # Training grid statistics only. No price standardization across time splits.
    changes = []
    for j in range(0, len(train), 512):
        q = raw(bars, train[j : j + 512])
        v = np.abs(np.diff(np.log(q[:, :, 3]), axis=1)) * 1e4
        changes.append(v[v > 0])
    scale = float(np.median(np.concatenate(changes)))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("invalid price unit")
    stats = dict(
        address=digest([train, cal, dev]),
        train=len(train),
        calibration=len(cal),
        support=support,
        unit=scale,
        tick_values=digest(tick.tolist()),
    )
    print("One-minute addresses and support", stats, flush=True)
    return bars, train, cal, dev, info, stats


def schedule(size, seed):
    rng = np.random.default_rng(seed + 44400)
    # Shuffle whole passes independently. Carry the last 1/2/3 rows across boundaries.
    order = np.concatenate([rng.permutation(size) for _ in range(CFG["epochs"])])
    result = order.reshape(-1, CFG["batch"])
    if (np.diff(np.sort(result, axis=1), axis=1) == 0).any():
        raise ValueError("Repeated window within one optimizer update")
    return result


def signature(a):
    return hashlib.sha256(np.ascontiguousarray(a, dtype="<i8").tobytes()).hexdigest()
