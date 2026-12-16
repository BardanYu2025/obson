"""Audited one-minute panels. No checkpoint execution here."""

import hashlib
from collections import defaultdict

import numpy as np

from .identity import CFG as P
from .identity import SOURCE, read, sha

DT = np.dtype([("m", "<i4"), ("x", "<f8", 7)])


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


def windows(quote):
    """Process one independent 512-bar observation per row."""
    if quote.ndim != 3 or quote.shape[1:] != (512, 4) or quote.dtype != np.float64:
        raise ValueError("Expect B x 512 x 4 raw float64 quotes")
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
    local = parts.astype(np.float32)
    obs = quote
    price = (1e4 * np.log(obs / obs[:, :1, :1])).astype(np.float32)
    truth = obs[:, :, 3]
    candidate = price[:, :, 3]
    if not (
        np.array_equal(truth > truth[:, -1:], candidate > candidate[:, -1:])
        and np.array_equal(truth < truth[:, -1:], candidate < candidate[:, -1:])
    ):
        raise ValueError("FP32 changes a strict comparison")
    return price, local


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


def panels(runs, bars):
    train = timeline(runs, bars, P["primary"], "train")[0][: P["pca_parents"]]
    if len(train) != P["pca_parents"]:
        raise ValueError("PCA support")
    out = {
        "train": dict(
            ix=np.array([q[2] for q in train], dtype="<i8"),
            phase=np.array([q[3] for q in train]),
        )
    }
    if digest(out["train"]["ix"]) != SOURCE["pca_starts"]:
        raise ValueError("PCA addresses")
    for part in ["calibration", "development"]:
        parents = timeline(runs, bars, P["primary"], part)[0]
        out[part] = {}
        for key, field in [("high", 1), ("low", 2)]:
            panel, stats = select(bars, parents, field)
            if stats != SOURCE["panel"][part][key]:
                raise ValueError(f"{part} {key}: cohort mismatch {stats}")
            out[part][key] = panel
    return out


def paired(bars, starts, end, field):
    # Intervention in absolute parent coordinates, then crop each independent window.
    if end not in [*P["ends"], P["expired"]]:
        raise ValueError("end")
    parent = bars["x"][starts[:, None] + np.arange(end), :4]
    lo, hi = P["positions"]
    v, ok = swap(parent[:, lo - 1 : hi], field)
    if not ok.all():
        raise ValueError("ineligible swap")
    altered = parent.copy()
    altered[:, lo - 1 : hi] = v
    result = np.stack([parent[:, -512:], altered[:, -512:]], 1)
    if not np.isfinite(result).all():
        raise ValueError("invalid prices")
    return result
