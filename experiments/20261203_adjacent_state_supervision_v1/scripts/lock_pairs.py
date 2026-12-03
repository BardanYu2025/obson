"""Rebuild locked training and diagnostic chains using input data and calendar only."""

import argparse
import gzip
import json
from collections import defaultdict
import pyarrow as pa
import pyarrow.parquet as pq
from pathlib import Path
import numpy as np
from src.adjacent import chain_prices, coordinates, restore_ohlc
from src.common import ROOT, digest, read_json, json_file
from src.dataset import Corpus, FIELDS, snapshot, minute_times, verified_bytes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("raw", type=Path)
    args = parser.parse_args()
    if (
        digest(args.cache / "catalogue.json")
        != read_json(ROOT / "configs/fit_scales.json")["catalogue"]
    ):
        raise ValueError("Wrong cache")
    ds = Corpus(args.cache)
    p = json.loads(gzip.decompress((ROOT / "configs/panels.json.gz").read_bytes()))
    design = read_json(ROOT / "configs/design.json")
    out = {}
    all_y = []
    audit = {}
    worst = 0.0
    for split, (pool, n) in enumerate(
        [("fit", design["fit_chains"]), ("decision", design["local_eval_chains"])]
    ):
        selected = []
        nonzero = np.zeros(4, dtype=int)
        for sid, end, _week in p[pool]:
            prices = chain_prices(ds.shard(sid), end, split)
            if prices is None:
                continue
            y = coordinates(prices)
            nonzero += np.count_nonzero(y, axis=0)
            restored = restore_ohlc(prices[:-1, 3], y)
            worst = max(worst, float(np.max(np.abs(restored / prices[1:] - 1))))
            if split == 0:
                all_y.extend(y)
            selected.append([sid, end])
            if len(selected) == n:
                break
        if len(selected) != n:
            raise ValueError("Insufficient eligible chains")
        audit[pool] = {
            "chains": n,
            "contracts": len(set(s for s, _ in selected)),
            "adjacent_pairs": 4 * n,
            "nonzero_coordinates": nonzero.tolist(),
        }
        out[pool] = selected
    out["scales"] = np.maximum(np.std(all_y, axis=0), 1e-5).tolist()
    out["active"] = (np.ptp(all_y, axis=0) > 0).tolist()
    out["fixed_normalized"] = (np.asarray(all_y[0]) / out["scales"]).tolist()
    out["fixed_normalized"] = [
        0.0 if active else value
        for active, value in zip(out["active"], out["fixed_normalized"])
    ]
    # Verify every supervised sequence against its own original month contract file.
    refs = defaultdict(list)
    records = snapshot()["files"]
    for pool in ("fit", "decision"):
        for sid, end in out[pool]:
            refs[sid].append(end)
    for sid, ends in refs.items():
        sh = ds.shard(sid)
        rec = records[sid]
        table = pq.read_table(
            pa.BufferReader(verified_bytes(args.raw / rec["path"], rec["sha256"])),
            columns=["datetime_nano", "datetime", *FIELDS[:4]],
        )
        times = minute_times(table)
        slots = (np.asarray(ends)[:, None] + np.arange(-4, 1)).flatten()
        idx = np.searchsorted(times, sh.time[slots])
        if not np.array_equal(times[idx], sh.time[slots]):
            raise ValueError("Missing raw time")
        raw = np.column_stack([table[key].to_numpy()[idx] for key in FIELDS[:4]])
        if not np.array_equal(raw, sh.bars[0]["v"][slots, :4]):
            raise ValueError("Raw prices differ")
    by_age = {}
    for label, sl in [("all", slice(None)), ("far", slice(0, 32))]:
        total = 0
        weeks = {}
        for sid, end, week in p["decision"]:
            sh = ds.shard(sid)
            close = sh.bars[0]["v"][end - 64 : end, 3][sl]
            wall = sh.time[end - 64 : end][sl]
            assert np.isfinite(close).all() and sh.segment[end - 64] == sh.segment[end]
            diff = np.sign(np.diff(close)) * (np.diff(wall) == 1)
            n = int((diff[1:] * diff[:-1] < 0).sum())
            total += n
            weeks[week] = weeks.get(week, 0) + n
        by_age[label] = {"turns": total, "by_week": weeks}
    if worst > 1e-12:
        raise ValueError("Raw bar inversion failed")
    json_file(ROOT / "configs/chains.json", out)
    json_file(
        ROOT / "reports/prescore/support.json",
        {
            "chains": audit,
            "worst_relative_inversion_error": worst,
            "minimum_turns_by_age": by_age,
            "scales_fit_only": out["scales"],
        },
    )


if __name__ == "__main__":
    main()
