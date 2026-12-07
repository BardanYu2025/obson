"""Independent raw OHLC check of the shipped qualifying windows. No model is involved."""

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from src.common import FIELDS, ROOT, save_json
from src.data import Market


def verify(root, cache):
    market = Market(cache)
    manifest = json.loads(
        gzip.decompress((ROOT / "configs/sources.json.gz").read_bytes())
    )
    files = {}
    for ref in manifest["files"]:
        files.setdefault(ref["contract"], []).append(ref)
    raw = {}
    checked = {}
    rng = np.random.default_rng(712)
    for period in (1, 5, 15):
        total = 0
        for split in ("train", "calibration", "development"):
            for addr in market.draw(split, period, 512, 4, rng):
                run, off = addr
                product, contract = market.runs[run][:2]
                if contract not in raw:
                    tables = []
                    for ref in files[contract]:
                        file = root / ref["path"]
                        assert (
                            hashlib.sha256(file.read_bytes()).hexdigest()
                            == ref["sha256"]
                        )
                        table = pq.read_table(file, columns=["datetime_nano", *FIELDS])
                        time = table["datetime_nano"].to_numpy() // 60_000_000_000 + 480
                        tables.append(
                            (
                                time,
                                np.column_stack([table[f].to_numpy() for f in FIELDS]),
                            )
                        )
                    time = np.concatenate([x[0] for x in tables])
                    values = np.concatenate([x[1] for x in tables])
                    time, ix = np.unique(time, return_index=True)
                    raw[contract] = (time, values[ix])
                time, values = raw[contract]
                bars = market.get(addr, 512)
                wanted = bars["time"][:, None] + np.arange(period)
                ix = np.searchsorted(time, wanted)
                np.testing.assert_array_equal(time[ix], wanted)
                v = values[ix]
                assert not (
                    (v[:, :, 4] == 0)
                    & (v[:, :, 1] == v[:, :, 2])
                    & (v[:, :, 5] == v[:, :, 6])
                ).any()
                expected = np.column_stack(
                    (
                        v[:, 0, 0],
                        v[:, :, 1].max(1),
                        v[:, :, 2].min(1),
                        v[:, -1, 3],
                        v[:, :, 4].sum(1),
                        v[:, 0, 5],
                        v[:, -1, 6],
                    )
                )
                np.testing.assert_equal(expected, bars["value"])
                total += len(bars)
        checked[period] = total
    return {
        "windows_per_period": 12,
        "actual_native_bars_reaggregated": checked,
        "contracts": len(raw),
        "fields_checked": list(FIELDS),
        "splits": ["train", "calibration", "development"],
        "model_execution": False,
    }


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    result = verify(a.data, a.cache)
    save_json(a.output, result)
    print(result)
