"""Verified market data, paired addresses and supervised questions. No torch dependency."""

from dataclasses import dataclass
from pathlib import Path
import hashlib
import os
import shutil
import numpy as np
from .identity import CFG, SOURCE, read, sha
from . import reference as ref

DT = np.dtype([("m", "<i4"), ("x", "<f8", 7)])


def market(work):
    default = Path("/root/autodl-tmp/babel-event-memory-v3/cache")
    old = Path(os.getenv("BABEL_CACHE", default))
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


def windows(bars, idx):
    data = np.stack([bars[int(start) : int(start) + 512]["x"][:, :4] for start in idx])
    if data.shape != (len(idx), 512, 4) or not np.isfinite(data).all() or data.min() <= 0:
        raise ValueError("Incomplete price input")
    return np.log(data / data[:, :1, :1]) * 1e4


def targets(x, start, end, k):
    v = x[:, start:end]
    return ref.classify(ref.terms(v, k).sum(1)), ref.price_excursion(v, k).max(1)


@dataclass(frozen=True)
class Question:
    start: int
    end: int
    lag: int
    rows: np.ndarray
    signs: np.ndarray
    sizes: np.ndarray
    pairs: np.ndarray
    token: str


def pools(runs):
    result = {}
    for per in CFG["periods"]:
        tmp = {}
        for i, (product, _, period, split, _, n) in enumerate(runs):
            if split != "train" or per != period or n < 512:
                continue
            if product in {"IF", "SA", "lh", "sn", "OI"}:
                raise ValueError("Withheld product")
            tmp.setdefault(product, []).append((i, n - 511))
        result[per] = [
            (np.asarray(ids)[:, 0], np.cumsum(np.asarray(ids)[:, 1])) for _, ids in sorted(tmp.items())
        ]
    return result


def draw(bank, runs, step, rng):
    rows = []
    for j, per in enumerate(CFG["periods"]):
        count = 10 + int((j + step) % 3 != 0)
        for number in rng.choice(len(bank[per]), count, replace=False):
            ids, cum = bank[per][number]
            slot = int(rng.integers(cum[-1]))
            index = int(cum.searchsorted(slot, side="right"))
            run = int(ids[index])
            local = slot - (int(cum[index - 1]) if index else 0)
            _, _, freq, stage, origin, n = runs[run]
            if stage != "train" or freq != per or not 0 <= local <= n - 512:
                raise ValueError("Address leaked")
            rows.append((per, run, local, origin + local))
    if len(rows) != CFG["batch"]:
        raise ValueError("Wrong batch")
    return np.array(rows, dtype="<i8")


def train_pairs(rows, bars, labels, rng):
    """One query gets both same-order and reversed-order lists, each with a random orientation."""
    first = bars["m"][rows[:, 3]]
    last = bars["m"][rows[:, 3] + 511]
    # Within a period draw() guarantees distinct products.
    out = []
    for i, (a, b) in enumerate(labels.tolist()):
        if not a or not b:
            continue
        allowed = (last + rows[:, 0] <= first[i]) & (rows[:, 0] == rows[i, 0])
        bins = [
            np.flatnonzero(allowed & (labels[:, 0] == u) & (labels[:, 1] == v))
            for u, v in ((a, b), (-a, -b), (a, -b), (-a, b))
        ]
        if not all(len(v) for v in bins):
            continue
        for m in (0, 1):
            left, right = (int(rng.choice(v)) for v in bins[2 * m : 2 * m + 2])
            swap = int(rng.integers(2))
            out.append(
                (
                    i,
                    right if swap else left,
                    left if swap else right,
                    1 - 2 * swap,
                    (1 - 2 * swap) * (1 - 2 * m),
                )
            )
    return np.array(out, dtype="<i8").reshape(-1, 5)


def schedule(runs, bars, validate=True):
    bank = pools(runs)
    items = []
    prefix = [bytes(32).hex()]
    rejected = 0
    for step in range(1, CFG["steps"] + 1):
        rng = np.random.default_rng([CFG["sampling"], step])
        length = int(rng.integers(71, 134))
        start = int(rng.integers(513 - length))
        end = start + length
        lag = int(rng.choice(CFG["lag"]))
        if lag in (7, 13):
            raise ValueError("Reserved lag")
        for attempt in range(128):
            rows = draw(bank, runs, step, rng)
            x = windows(bars, rows[:, 3])
            signs, sizes = targets(x, start, end, lag)
            pairs = train_pairs(rows, bars, signs, rng)
            if len(pairs):
                break
            rejected += 1
        else:
            raise ValueError("No matched training group")
        # The original price bytes are pinned separately. Hash discrete identities, not libm roundoff.
        token = hashlib.sha256(
            np.array([step, start, end, lag], dtype="<i8").tobytes()
            + rows.tobytes()
            + signs.tobytes()
            + pairs.tobytes()
        ).hexdigest()
        prefix.append(hashlib.sha256(bytes.fromhex(prefix[-1] + token)).hexdigest())
        for v in (rows, signs, sizes, pairs):
            v.flags.writeable = False
        items.append(Question(start, end, lag, rows, signs, sizes, pairs, token))
    stats = dict(
        digest=prefix[-1],
        steps=len(items),
        windows=len(items) * CFG["batch"],
        redraws=rejected,
        comparisons=sum(len(q.pairs) for q in items),
        zero_signs=sum(int((q.signs == 0).sum()) for q in items),
        zero_sizes=sum(int((q.sizes == 0).sum()) for q in items),
        by_period={str(k): int(sum((q.rows[:, 0] == k).sum() for q in items)) for k in CFG["periods"]},
    )
    if validate and stats != SOURCE["exposure"]:
        raise ValueError(f"Training population mismatch: {stats}")
    return items, prefix, stats
