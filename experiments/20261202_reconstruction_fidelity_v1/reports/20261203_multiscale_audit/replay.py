"""Read frozen input arrays and emitted statistics, without loading a neural model.

Run from the repository root with NumPy and python replay.py --cache DIR --archive FILE.
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
import sys
import tarfile
from types import SimpleNamespace

import numpy as np

experiment = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(experiment))
from src.common import PERIODS
from src.views import U, sample


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(rows, key):
    values = [r[key] for r in rows]
    return {
        "windows": len(rows),
        "up": sum(v["up"] for v in values),
        "down": sum(v["down"] for v in values),
        "up_hits": sum(v["up_hits"] for v in values),
        "down_hits": sum(v["down_hits"] for v in values),
        "median_correlation": float(np.median([v["correlation"] for v in values])),
        "span_pass": sum(0.7 <= v["span"] <= 1.3 for v in values),
    }


def audit(cache, archive):
    protocol = experiment / "configs"
    lock = json.loads((protocol / "fit_scales.json").read_text())
    assert sha(cache / "catalogue.json") == lock["catalogue"]
    catalog = json.loads((cache / "catalogue.json").read_text())["files"]
    stats = {k: np.asarray(v) for k, v in lock["scales"].items()}
    cases = json.loads((protocol / "validation.json").read_text())["cases"]
    assert sha(archive) == "607e010f0cef6c4486299e9274e20730a16054b4cf953dc4efc084be94a08b9f"
    by_run = {}
    with tarfile.open(archive) as t:
        for arm in ("P2", "P3"):
            for seed in (42, 43):
                run = f"path64-{arm}-{seed}"
                by_run[run] = json.load(t.extractfile(f"runs/{run}/monitor-5000/windows.json"))

    shards = {}
    counts = Counter()
    short_hours = Counter()
    ages = []
    relation_errors = []
    minute_ohlc_max = np.zeros(4)
    small_moves = []
    window_groups = {"uninterrupted": [], "session_gap": []}
    delta1_scale = json.loads((protocol / "path_scales.json").read_text())["sd"][4]
    for i, case in enumerate(cases):
        sid = case["source"]
        if sid not in shards:
            def load(name):
                key = f"s{sid:04d}/{name}.npy"
                path = cache / key
                assert sha(path) == catalog[key]
                return np.load(path, mmap_mode="r", allow_pickle=False)
            shards[sid] = SimpleNamespace(time=load("time"), segment=load("segment"),
                                        flags=load("flags"), bars=[load(p) for p in PERIODS])
        shard = shards[sid]
        end = case["row"]
        s = sample(shard, end, stats)
        assert shard.time[end] == case["minute_start_shanghai"]
        for p, b in enumerate(shard.bars):
            visible = np.flatnonzero(s.period == p)
            stop = b["b"].searchsorted(end, side="right")
            assert np.array_equal(end + s.geom[visible, 1], b["b"][stop-len(visible):stop])
            if not len(visible):
                assert stop == 0
            assert np.all(s.geom[visible, 3] <= 0)
        ix = np.flatnonzero((s.period == 0) & (s.age > 0) & (s.age <= 64)
                            & np.isfinite(s.target[:, 0]) & np.isfinite(s.physical[:, :4]).all(1))
        assert len(ix) == case["true_eligible_slots"]
        if len(ix) != 64:
            continue
        assert np.array_equal(s.age[ix], np.arange(64, 0, -1))
        counts["windows"] += 1
        counts["minute_targets"] += len(ix)
        counts["reachable_from_input_and_anchor"] += int(s.reachable[ix].sum())
        rel = np.expm1(s.visible_close[ix] - s.target[ix, 0])
        relation_errors.extend(np.abs(rel[np.isfinite(rel)]).tolist())
        # Independent inverse using only clean 1-minute features and the last close.
        # The 65th row supplies the known anchor and the return into it.
        current = np.flatnonzero((s.period == 0) & s.current)
        assert len(current) == 1
        seq = np.r_[ix, current]
        x = s.x[seq].astype(np.float64)
        fields = x[:, :9] * stats["x_sd"][0] + stats["x_mu"][0]
        valid = x[:, 9:18].astype(bool)
        if valid[1:, 0].all() and valid[:, [1, 2, 3, 8]].all():
            logs = fields[:, :4] * np.exp(fields[:, 8:9])
            returns = logs[1:, 0] + logs[1:, 1]
            close = s.anchor * np.exp(-np.cumsum(returns[::-1])[::-1])
            opening = close * np.exp(-logs[:-1, 1])
            high = np.maximum(opening, close) * np.exp(logs[:-1, 2])
            low = np.minimum(opening, close) * np.exp(-logs[:-1, 3])
            estimated = np.column_stack((opening, high, low, close))
            minute_ohlc_max = np.maximum(minute_ohlc_max, np.abs(estimated / s.physical[ix, :4] - 1).max(axis=0))
            counts["minute_only_inverted_slots"] += len(ix)
        wall = s.geom[ix, 3]
        adj = np.diff(wall) == 1
        name = "uninterrupted" if adj.all() else "session_gap"
        window_groups[name].append(i)
        ages.append(int(wall[-1] - wall[0] + 1))
        bars60 = np.flatnonzero((s.period == 3) & np.isfinite(s.physical[:, 3]))
        short_hours.update((s.geom[bars60, 1] - s.geom[bars60, 0]).astype(int).tolist())
        change = np.diff(s.physical[ix, 3])
        moved = adj & (change != 0)
        logchange = np.diff(np.log(s.physical[ix, 3]))
        small_moves.extend((np.abs(logchange[moved]) / delta1_scale).tolist())
        counts["same_clock_pairs"] += int(adj.sum())
        counts["nonzero_directions"] += int(moved.sum())
        counts["same_clock_flat_pairs"] += int((adj & (change == 0)).sum())
        # Each valid group's two unknown offsets act on the corresponding basis row.
        # Distinct groups have distinct offsets. Inactive groups have no offset.
        signatures = [(int(g), *U[j].tolist()) if g >= 0 and s.facts[g, 4] else None
                      for g, j in zip(s.block[ix], s.slot[ix])]
        locked = np.array([a == b for a,b in zip(signatures,signatures[1:])])
        counts["direction_pairs_invariant_under_final_projection"] += int((locked & moved).sum())
        counts["up_invariant"] += int((locked & adj & (change > 0)).sum())
        counts["down_invariant"] += int((locked & adj & (change < 0)).sum())
        for rows in by_run.values():
            assert rows[i]["deployed"]["up"] == int((moved & (change > 0)).sum())
            assert rows[i]["deployed"]["down"] == int((moved & (change < 0)).sum())
    groups = {}
    for run, windows in by_run.items():
        groups[run] = {}
        for name, ids in {"all": sorted(sum(window_groups.values(),[])), **window_groups}.items():
            rows = [windows[k] for k in ids]
            groups[run][name] = {stage: summarize(rows, stage)
                                 for stage in ("before_correction", "deployed")}
    assert counts["windows"] == 119 and counts["nonzero_directions"] == 6076
    return {
        "address_sha256": sha(protocol / "validation.json"),
        "input_archive_sha256": sha(archive),
        "cache_catalogue_sha256": lock["catalogue"],
        "panel_addresses_replayed": len(cases),
        "split": "fixed monitoring validation, 2022 Q4",
        "counts": dict(counts),
        "max_relative_close_error_visible_graph": max(relation_errors),
        "max_relative_errors_minute_only_ohlc": minute_ohlc_max.tolist(),
        "windows_by_clock_continuity_within_scored_64": {k: len(v) for k,v in window_groups.items()},
        "inclusive_wall_minutes_first_last_scored_bar_min_median_max": [int(min(ages)),float(np.median(ages)),int(max(ages))],
        "clock_adjacent_nonzero_flat_prediction_abs_error_over_training_1min_scale": {
            "fit_scale": delta1_scale,"median":float(np.median(small_moves)),
            "below_half_scale":int(np.sum(np.asarray(small_moves)<0.5)),
            "below_one_scale":int(np.sum(np.asarray(small_moves)<1.0)),
        },
        "observed_hour_branch_durations_valid_tokens_with_repeat_across_endpoints":dict(sorted(short_hours.items())),
        "by_run_and_clock_regime":groups,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--archive", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.cache, args.archive), ensure_ascii=False, indent=2, allow_nan=False))
