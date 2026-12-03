"""CPU-only release preparation. Output contains addresses and data-support counts."""

import argparse
from bisect import bisect_left, insort
import csv
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
from src.common import ROOT, digest, read_json
from src.dataset import Corpus, snapshot


def main():
    parser = argparse.ArgumentParser()
    for key in ("cache", "previous_panel", "metadata"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    design = read_json(ROOT / "configs/design.json")
    assert (
        digest(args.cache / "catalogue.json")
        == read_json(ROOT / "configs/fit_scales.json")["catalogue"]
    )
    corpus = Corpus(args.cache)
    files = snapshot()["files"]
    rng = np.random.default_rng(design["panel_seed"])
    with args.metadata.open(encoding="utf-8-sig") as stream:
        ticks = {
            r["instrument_id"]: float(r["price_tick"])
            for r in csv.DictReader(stream)
            if r["ins_class"] == "FUTURE" and r["price_tick"]
        }
    old = read_json(args.previous_panel)["cases"]
    panels = {}
    tick_info = {}
    for label, split, size in (
        ("fit", 0, design["fit_windows"]),
        ("decision", 1, design["decision_windows"]),
    ):
        blocked = {}
        if split:
            for c in old:
                insort(blocked.setdefault(c["source"], []), c["row"])
        rows = []
        while len(rows) < size:
            sid, end = corpus.draw(split, 0, rng)
            sid, end = int(sid), int(end)
            kept = blocked.setdefault(sid, [])
            pos = bisect_left(kept, end)
            if any(abs(q - end) <= 64 for q in kept[max(0, pos - 1) : pos + 1]):
                continue
            sh = corpus.shard(sid)
            if end < 64 or sh.segment[end - 64] != sh.segment[end]:
                continue
            close = sh.bars[0]["v"][end - 64 : end, 3]
            if not np.isfinite(close).all() or (split and np.ptp(close) == 0):
                continue
            assert sh.flags[end, 0] == split
            rec = files[sid]
            if split and str(sid) not in tick_info:
                tick = ticks.get(rec["symbol"], ticks.get(rec["contract"]))
                assert tick and tick > 0
                bars = sh.bars[0]["v"][:, :4]
                observed = bars[np.isfinite(bars).all(1)] / tick
                assert np.max(np.abs(observed - np.rint(observed))) < 1e-6
                assert np.any(
                    (np.diff(sh.time) == 1)
                    & np.isclose(np.abs(np.diff(bars[:, 3])), tick, atol=1e-7, rtol=0)
                )
                tick_info[str(sid)] = tick
            insort(kept, end)
            rows.append([sid, end, int((sh.trade_day[end] + 3) // 7)])
        panels[label] = rows
    panels["tick_by_source"] = tick_info
    panels["old_panel_sha256"] = digest(args.previous_panel)
    panels["metadata_sha256"] = digest(args.metadata)
    out = ROOT / "configs/panels.json.gz"
    blob = gzip.compress(json.dumps(panels, separators=(",", ":")).encode(), mtime=0)
    out.write_bytes(blob)
    print(
        len(panels["fit"]),
        len(panels["decision"]),
        len(tick_info),
        hashlib.sha256(blob).hexdigest(),
        flush=True,
    )


if __name__ == "__main__":
    main()
