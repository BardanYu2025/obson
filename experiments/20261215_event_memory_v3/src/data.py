"""Time-isolated sampling, exact field identities and independently cropped views."""

import hashlib
import json
import struct
from collections import defaultdict
from pathlib import Path

import numpy as np

from .common import DESIGN, ROOT, sha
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
            catalog["design"] != sha(ROOT / "configs/market-source.json")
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
