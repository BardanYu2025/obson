"""One frozen training cohort and the parent's paired one-minute development windows."""

import json
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from .common import ROOT, sha
from .prepare import BAR, prepare

CONFIG = json.loads((ROOT / "configs/diagnostic.json").read_text())
LO, HI = 254, 448  # 194 bars, 193 adjacent moves, 192 centers (lags 256 down to 65).


def find_cache(parent, explicit, raw, work):
    if explicit is not None:
        return explicit
    candidates = [parent / "cache", work / "cache"]
    for name in (
        "babel-price-autoencoder-v1",
        "babel-single-period-v3",
        "babel-single-period-v2",
    ):
        candidates.append(parent.parent / name / "cache")
    for candidate in candidates:
        if (candidate / "catalog.json").is_file() and (
            candidate / "bars.bin"
        ).is_file():
            return candidate
    if not (raw / "month_contracts/bars").is_dir():
        raise FileNotFoundError(
            f"Set --cache to the 96G cache (catalog.json and bars.bin), or --data to tqdata_2015: {raw}"
        )
    with tempfile.TemporaryDirectory(dir=work) as temp:
        stage = Path(temp) / "prepared"
        prepare(raw, stage)
        Market(stage)  # Verify both hashes before publication.
        stage.rename(work / "cache")
    return work / "cache"


class Market:
    def __init__(self, cache):
        if sha(cache / "catalog.json") != CONFIG["identity"]["catalog"]:
            raise ValueError(f"Wrong parent catalog: {cache}")
        catalog = json.loads((cache / "catalog.json").read_text())
        if (
            sha(cache / "bars.bin") != catalog["bars_sha256"]
            or catalog["bars_sha256"] != CONFIG["bars_sha256"]
        ):
            raise ValueError("Market bar digest mismatch")
        self.runs = catalog["runs"]
        self.bars = np.memmap(cache / "bars.bin", dtype=BAR, mode="r")

    def get(self, address, split):
        run, offset = address
        if not 0 <= run < len(self.runs):
            raise ValueError("Invalid market run")
        _, _, period, stored_split, start, length = self.runs[run]
        if period != 1 or stored_split != split or not 0 <= offset <= length - 512:
            raise ValueError(
                f"Window outside its one-minute {split} support: {address}"
            )
        return self.bars[start + offset : start + offset + 512]


def cohort(market):
    fixed = json.loads((ROOT / "configs/cohort.json").read_text())
    if fixed["catalog"] != CONFIG["identity"]["catalog"]:
        raise ValueError("Addresses belong to another cache")
    fitted = fixed["fit"]
    intervals = defaultdict(list)
    for address in fitted:
        times = market.get(address, "train")["time"]
        intervals[market.runs[address[0]][1]].append((int(times[0]), int(times[-1])))
    if len(fitted) != CONFIG["fit_windows"]:
        raise ValueError("Fit cohort length changed")
    for group in intervals.values():
        group.sort()
        if any(end >= nxt for (_, end), (nxt, _) in zip(group, group[1:])):
            raise ValueError("Overlapping fit windows in one contract")
    panel = fixed["development"]
    for addr, donor, block, inside in zip(
        panel["addresses"],
        panel["donors"],
        panel["blocks"],
        panel["inside"],
        strict=True,
    ):
        target = market.get(addr, "development")["time"]
        size = 28 * 1440
        eligible = False
        if donor is not None:
            other = market.get(donor, "development")["time"]
            if market.runs[addr[0]][:2] != market.runs[donor[0]][:2] or not (
                target[-1] < other[0] or other[-1] < target[0]
            ):
                raise ValueError("Wrong-history control overlaps or changes contract")
            eligible = (
                target[0] // size == other[0] // size == other[-1] // size == block
            )
        if block != target[-1] // size or bool(eligible) != inside:
            raise ValueError("Frozen block assignment mismatch")
    keep = np.asarray(panel["inside"], dtype=bool)
    if (
        keep.sum() != CONFIG["expected_windows"]
        or len(np.unique(np.asarray(panel["blocks"])[keep]))
        != CONFIG["expected_blocks"]
    ):
        raise ValueError("Development support changed")
    return fitted, panel


def returns(prices):
    close = prices[..., 3]
    return 1e4 * np.log(close[:, 1:] / close[:, :-1])


def input_oracle(x):
    body, gap = np.sinh(x.astype(np.float64)[..., [0, 3]]).transpose(2, 0, 1) / 1000
    return (1e4 * (np.log1p(body) + np.log1p(gap)))[:, 1:]
