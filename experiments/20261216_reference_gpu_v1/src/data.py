"""Verified market data, paired addresses and supervised questions. No torch dependency."""

from pathlib import Path
import hashlib
import os
import shutil
import numpy as np
from .identity import CFG, SOURCE, read, sha
from .pool import addresses

DT = np.dtype([("m", "<i4"), ("x", "<f8", 7)])


def market(work):
    default = Path("/root/autodl-tmp/babel-event-memory-v3/cache")
    old = Path(os.getenv("BABEL_CACHE", default))
    if "BABEL_CACHE" not in os.environ and not old.exists():
        other = Path("/root/autodl-tmp/babel-position-memory-v1/cache")
        if (other / "catalog.json").is_file():
            old = other
    if "BABEL_CACHE" in os.environ and not (old / "catalog.json").is_file():
        raise ValueError("Explicit cache not found")
    if (old / "catalog.json").is_file() or (old / "bars.bin").is_file():
        folder = old
    else:
        folder = work / "cache"
        if not (folder / "catalog.json").exists():
            if shutil.disk_usage(work).free < (CFG["free_disk_gib"] + 4) * 2**30:
                raise OSError("Need 7 GiB total to rebuild cache")
            from .prepare import prepare

            raw = Path(os.getenv("BABEL_DATA", "/root/autodl-tmp/tqdata_2015"))
            prepare(raw, folder)
    return load_market(folder)


def load_market(folder):
    for name, h in SOURCE["cache"].items():
        if sha(folder / name) != h:
            raise ValueError(f"Wrong cache: {folder / name}")
    manifest = read(folder / "catalog.json")
    if (
        manifest["inputs"] != SOURCE["inputs_hash"]
        or manifest["design"] != SOURCE["design_hash"]
        or manifest["bars_sha256"] != SOURCE["cache"]["bars.bin"]
    ):
        raise ValueError("Metadata mismatch")
    print("Verified market cache", folder, flush=True)
    bars = np.memmap(folder / "bars.bin", mode="r", dtype=DT)
    return manifest["runs"], bars


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def schedule(runs):
    """One common immutable plan for both seeds and both origins, no per-arm RNG."""
    rng = np.random.default_rng(CFG["schedule_seed"])
    matrix = []
    counts = {}
    total = CFG["updates"] * CFG["per_period"]
    for period in CFG["periods"]:
        by_product = {}
        for product, contract, p, split, start, n in runs:
            if split == "train" and p == period and n >= 513:
                by_product.setdefault(product, []).append((start, n - 512))
        keys = sorted(by_product)
        if not keys:
            raise ValueError("No valid train parents")
        names = np.concatenate(
            [
                rng.permutation(len(keys))
                for _ in range((total + len(keys) - 1) // len(keys))
            ]
        )[:total]
        offsets = np.empty(total, dtype="<i8")
        counts[str(period)] = {}
        for i, name in enumerate(keys):
            rows = np.where(names == i)[0]
            starts, sizes = np.asarray(by_product[name], dtype=np.int64).T
            ends = np.cumsum(sizes)
            draws = rng.integers(ends[-1], size=len(rows))
            slots = np.searchsorted(ends, draws, side="right")
            offsets[rows] = starts[slots] + draws - (ends[slots] - sizes[slots])
            counts[str(period)][name] = len(rows)
        matrix.append(offsets.reshape(CFG["updates"], -1))
    schedule = np.concatenate(matrix, axis=1)
    return schedule, counts


def panels(runs, bars):
    return {
        (part, p): addresses(runs, bars, p, part)
        for part in ("calibration", "development")
        for p in CFG["periods"]
    }


def raw(bars, idx):
    a = bars["x"][np.asarray(idx, dtype=np.int64)[:, None] + np.arange(513), :4]
    if not np.isfinite(a).all() or a.min() <= 0:
        raise ValueError("Invalid price")
    return a


def as_inputs(quote):
    """Take the anchors independently, compute local ratios without re-anchoring."""
    if quote.ndim != 3 or quote.shape[1:] != (513, 4) or quote.dtype != np.float64:
        raise ValueError("Expect B x 513 x 4 raw float64 quotes")
    if not np.isfinite(quote).all() or quote.min() <= 0:
        raise ValueError("Nonpositive quote")
    o, h, low, c = quote.transpose(2, 0, 1)
    if (h < np.maximum(o, c)).any() or (low > np.minimum(o, c)).any():
        raise ValueError("OHLC")
    gap = np.pad(1e4 * np.log(o[:, 1:] / c[:, :-1]), ((0, 0), (1, 0)))
    parts = np.stack(
        [
            gap,
            1e4 * np.log(c / o),
            1e4 * np.log(h / np.maximum(o, c)),
            1e4 * np.log(np.minimum(o, c) / low),
        ],
        -1,
    )
    local = np.concatenate([parts[:, :512], parts[:, 1:]]).astype(np.float32)
    local[:, 0, 0] = 0
    obs = np.concatenate([quote[:, :512], quote[:, 1:]])
    price = (1e4 * np.log(obs / obs[:, :1, :1])).astype(np.float32)
    truth = obs[:, :, 3]
    candidate = price[:, :, 3]
    if not (
        np.array_equal(truth > truth[:, -1:], candidate > candidate[:, -1:])
        and np.array_equal(truth < truth[:, -1:], candidate < candidate[:, -1:])
    ):
        raise ValueError("FP32 changes a strict comparison")
    # Pointwise logs before masking. No gap, hidden neighbor or window anchor on cards.
    cards = 1e4 * np.log(np.stack((c[:, 33:97], c[:, 321:385]), axis=1))
    return price, local, cards


def chunks(bars, offsets):
    n = CFG["eval_batch"]
    for start in range(0, len(offsets), n):
        q = raw(bars, offsets[start : start + n])
        yield q, as_inputs(q)


def offset_array(sequence):
    return np.asarray([row[2] for row in sequence], dtype="<i8")


def exposures(runs, bars):
    table, counts = schedule(runs)
    panel = panels(runs, bars)
    result = dict(schedule=digest(table), products=counts, panels={})
    for (part, p), seq in panel.items():
        ix = offset_array(seq)
        if part == "calibration":
            lock = SOURCE["calibration"][str(p)]
            if len(seq) != lock["count"] or digest(ix) != lock["offset_sha256"]:
                raise ValueError("calibration")
        result["panels"][part + str(p)] = {"count": len(seq), "offsets": digest(ix)}
    return table, panel, result
