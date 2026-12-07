"""Time-isolated sampling, exact field identities and independently cropped views."""

import json
import hashlib
import struct
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .common import BLOCK_DAYS, DESIGN, ROOT, sha
from .prepare import BAR

AGES = ((0, 0), (1, 16), (17, 64), (65, 256), (257, 511))


def exposure_digest(previous, addresses):
    digest = hashlib.sha256(bytes.fromhex(previous))
    for run, offset in addresses:
        digest.update(struct.pack(">II", run, offset))
    return digest.hexdigest()


class Market:
    def __init__(self, cache):
        cache = Path(cache)
        self.receipt = sha(cache / "catalog.json")
        catalog = json.loads((cache / "catalog.json").read_text())
        if (
            catalog["design"] != sha(ROOT / "configs/design.json")
            or catalog["inputs"] != sha(ROOT / "configs/sources.json.gz")
            or catalog["bars_sha256"] != sha(cache / "bars.bin")
        ):
            raise ValueError("Prepared market identity mismatch")
        self.bars = np.memmap(cache / "bars.bin", dtype=BAR, mode="r")
        self.runs = catalog["runs"]
        self.pools = defaultdict(list)
        for i, (_, _, per, split, _, n) in enumerate(self.runs):
            if n >= 512:
                self.pools[split, per].append(i)
        self.tables = {}
        for key, indexes in self.pools.items():
            for size in (512, 513):
                ids = [i for i in indexes if self.runs[i][5] >= size]
                if ids:
                    self.tables[(*key, size)] = (
                        np.array(ids),
                        np.cumsum([self.runs[i][5] - size + 1 for i in ids]),
                    )

    def get(self, addr, length):
        idx, offset = addr
        start, n = self.runs[idx][4:]
        if offset < 0 or offset + length > n:
            raise ValueError("Window crosses a qualified run")
        return self.bars[start + offset : start + offset + length]

    def draw(self, split, period, size, count, rng):
        ids, cum = self.tables[split, period, size]
        flat = rng.integers(cum[-1], size=count)
        row = np.searchsorted(cum, flat, side="right")
        offsets = flat - np.where(row > 0, cum[np.maximum(0, row - 1)], 0)
        return [(int(i), int(o)) for i, o in zip(ids[row], offsets)]

    def training(self, step):
        rng = np.random.default_rng(
            np.random.SeedSequence([DESIGN["split_seed"], step])
        )
        periods = [p for p in DESIGN["periods"] if ("train", p, 513) in self.tables]
        if not periods:
            raise ValueError("No valid training pairs")
        batch = DESIGN["pairs_per_update"]
        plans = [periods[(step + i) % len(periods)] for i in range(batch)]
        addresses = [
            a for p in periods for a in self.draw("train", p, 513, plans.count(p), rng)
        ]
        rng.shuffle(addresses)
        return addresses

    def panel(self, split, per, cap):
        # Disjoint raw support within each contract and period. Sample across market weeks first.
        by_week = defaultdict(list)
        for idx in self.pools[split, per]:
            n = self.runs[idx][5]
            for offset in range(0, n - 511, 512):
                b = self.get((idx, offset), 512)
                if (
                    split == "final"
                    and self.runs[idx][0] not in DESIGN["held_products"]
                ):
                    cutoff = np.datetime64(DESIGN["legacy_unseen_after"], "m").astype(
                        int
                    )
                    if b["time"][0] < cutoff:
                        continue
                week = (int(b["time"][-1]) // 1440 + 3) // 7
                by_week[week].append((idx, offset))
        rng = np.random.default_rng(
            [
                DESIGN["split_seed"],
                per,
                {"train": 0, "calibration": 1, "development": 2, "final": 3}[split],
            ]
        )
        weeks = list(sorted(by_week))
        rng.shuffle(weeks)
        for rows in by_week.values():
            rng.shuffle(rows)
        result = []
        while weeks and len(result) < cap:
            for week in weeks:
                if len(result) < cap:
                    result.append(by_week[week].pop())
            weeks = [w for w in weeks if by_week[w]]
        return result


def rational(n, d):
    g = np.gcd(np.abs(n), d)
    num, den = n // g, d // g
    if np.max(np.abs(num)) >= 2**31 or np.max(den) >= 2**31:
        raise ValueError("Exact reduced ratio exceeds field key format")
    return num * (2**31) + den


def features(bars, periods):
    """Vectorized [N,T] independent windows. No information from either outside edge."""
    raw = bars["value"]
    o, h, low, c = np.moveaxis(np.rint(raw[:, :, :4] * 10000).astype(np.int64), -1, 0)
    vol, oi0, oi1 = np.moveaxis(raw[:, :, 4:], -1, 0)
    prev = np.concatenate((c[:, :1], c[:, :-1]), axis=1)
    diffs = (c - o, h - np.maximum(o, c), np.minimum(o, c) - low, c - prev)
    denominators = (o, o, o, prev)
    ratios = [n / d for n, d in zip(diffs, denominators)]
    delta = oi1 - oi0
    qty_ok = [np.isfinite(a) & (a >= 0) for a in (vol, oi0, oi1)]
    valid = np.ones((*o.shape, 6), dtype=bool)
    valid[:, 0, 3] = False
    valid[:, :, 4], valid[:, :, 5] = qty_ok[0], qty_ok[1] & qty_ok[2]
    qty = [np.where(ok, x, 0.0) for x, ok in zip((vol, oi0, oi1), qty_ok)]
    delta = np.where(valid[:, :, 5], delta, 0.0) + 0.0
    identities = [rational(n, d) for n, d in zip(diffs, denominators)]
    identities += [(qty[0] + 0.0).view(np.int64), delta.view(np.int64)]
    fields = [np.arcsinh(1000 * x) for x in ratios]
    fields += [np.log1p(qty[0]) / 10, np.arcsinh(delta) / 8]
    gap = np.arcsinh(1000 * (o - prev) / prev)
    gap[:, 0] = 0
    edge = valid[:, :, 3].astype(float)
    idle = np.zeros_like(gap)
    idle[:, 1:] = (
        np.log1p(
            np.maximum(0, np.diff(bars["time"], axis=1) - np.asarray(periods)[:, None])
        )
        / 8
    )
    x = np.stack(
        [
            *fields[:3],
            gap,
            np.log1p(qty[0]) / 10,
            np.log1p(qty[1]) / 12,
            np.log1p(qty[2]) / 12,
            edge,
            *qty_ok,
            idle,
        ],
        axis=-1,
    )
    return {
        "x": x.astype("f4"),
        "keys": np.stack(fields, -1).astype("f4"),
        "ids": np.stack(identities, -1),
        "valid": valid,
    }


def batch(market, addresses, paired, device):
    count = 513 if paired else 512
    raw = np.stack([market.get(a, count) for a in addresses])
    periods = [market.runs[a[0]][2] for a in addresses]
    if paired:
        views = np.concatenate([raw[:, :-1], raw[:, 1:]], axis=0)
        periods = periods + periods
    else:
        views = raw
    return {
        k: torch.as_tensor(v, device=device)
        for k, v in features(views, periods).items()
    }


def qualification(market):
    # Exact distinct native bars participating in windows, plus exact window denominators.
    cells = {}
    for idx, (product, contract, period, split, start, n) in enumerate(market.runs):
        key = (split, period, product)
        cell = cells.setdefault(
            key,
            {
                "windows": 0,
                "pairs": 0,
                "contracts": set(),
                "blocks": set(),
                "age_support": [[0] * 6 for _ in AGES],
            },
        )
        cell["windows"] += n - 511
        cell["pairs"] += n - 512
        cell["contracts"].add(contract)
        bars = market.bars[start : start + n]
        cell["blocks"].update(
            ((bars["time"][511:] // 1440) // BLOCK_DAYS[str(period)]).tolist()
        )
        v = bars["value"]
        upper = v[:, 1] > np.maximum(v[:, 0], v[:, 3])
        lower = v[:, 2] < np.minimum(v[:, 0], v[:, 3])
        sign = np.sign(np.diff(v[:, 3]))
        peaks = np.r_[False, (sign[:-1] > 0) & (sign[1:] < 0), False]
        valleys = np.r_[False, (sign[:-1] < 0) & (sign[1:] > 0), False]
        centers = np.ones(n, dtype=bool)
        centers[[0, -1]] = False
        # Count (window, address) exposures analytically from possible endpoints.
        ix = np.arange(n)
        for j, (lo, hi) in enumerate(AGES):

            def exposures(a, b):
                return np.maximum(
                    0, np.minimum(n - 1, ix + b) - np.maximum(511, ix + a) + 1
                )

            w = exposures(lo, hi)
            wc = exposures(max(1, lo), min(510, hi))
            sums = [
                w.sum(),
                w @ upper,
                w @ lower,
                wc @ peaks,
                wc @ valleys,
                wc @ (centers & ~peaks & ~valleys),
            ]
            cell["age_support"][j] = [
                a + int(b) for a, b in zip(cell["age_support"][j], sums)
            ]
    rows = []
    for (split, per, prod), c in sorted(cells.items()):
        rows.append(
            dict(
                split=split,
                period=per,
                product=prod,
                block_days=BLOCK_DAYS[str(per)],
                **{
                    **c,
                    "contracts": len(c["contracts"]),
                    "blocks": sorted(c["blocks"]),
                },
            )
        )
    return {
        "age_columns": [
            "bar_exposures",
            "nonzero_upper",
            "nonzero_lower",
            "peak",
            "valley",
            "other_center",
        ],
        "age_bands": AGES,
        "rows": rows,
        "catalog_sha256": market.receipt,
    }
