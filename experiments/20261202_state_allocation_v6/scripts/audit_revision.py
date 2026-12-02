"""Audit the witnessed price edges, market-week support, and panels before scoring models."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from src.common import HORIZONS, PERIODS, digest, json_file
from src.comparison import context_weeks
from src.dataset import snapshot
from src.frozen import addresses, flattened, standardized_input, standard
from src.metrics import description_cases
from src.panel import NATURAL_PANEL, panel_rows
from src.run import PROTOCOL, ready_data
from src.views import sample, spans_for_mask


def audit(raw, cache):
    corpus, stats = ready_data(cache)
    manifest = snapshot()
    counts = np.zeros(4, dtype=int)
    for product, clock in manifest["clocks"].items():
        main_path = raw / "main" / (product + ".parquet")
        assert (
            digest(main_path) == clock["main"]
            and digest(raw / "mapping" / (product + ".csv")) == clock["mapping"]
        )
        main = (
            pq.read_table(main_path, columns=["datetime_nano"])[0].to_numpy()
            // 60_000_000_000
            + 480
        )
        for rec in (rec for rec in manifest["files"] if rec["product"] == product):
            assert digest(raw / rec["path"]) == rec["sha256"]
            sh = corpus.shard(rec["id"])
            for p, b in enumerate(sh.bars):
                assert not (b["link"] & ~b["price_link"]).any()
                edges = np.flatnonzero(b["price_link"] & ~b["link"])
                counts[p] += len(edges)
                if not len(edges):
                    continue
                before, after = b["b"][edges - 1], b["a"][edges]
                np.testing.assert_array_equal(before + 1, after)
                assert np.all(sh.segment[before] == sh.segment[after])
                left, right = sh.time[before], sh.time[after]
                loc = np.searchsorted(main, left)
                np.testing.assert_array_equal(main[loc], left)
                np.testing.assert_array_equal(main[loc + 1], right)
                assert ((right - left) > 1).all()
                assert (
                    np.isfinite(b["v"][edges, 0]).all()
                    and np.isfinite(b["v"][edges - 1, 3]).all()
                )
    cases = []
    linked = 0
    max_error = 0.0
    mask_regions = Counter()
    for i, (sid, row) in enumerate(addresses(corpus, 2, 0, 128)):
        sh = corpus.shard(sid)
        cases.append((0, 0, sid, row, (sh.trade_day[row] + 3) // 7))
        rng = np.random.default_rng([727, 2, 1, i])
        ms, mr = corpus.draw(2, 1, rng)
        masked = corpus.shard(ms)
        holes = spans_for_mask(masked, mr, rng)
        for start in holes:
            t = masked.time[start] % 1440
            mask_regions["night" if t >= 1260 or t < 150 else "day"] += 1
        for data, end, hidden in ((sh, row, ()), (masked, mr, holes)):
            s = sample(data, end, stats, hidden)
            valid = s.reachable
            linked += int(valid.sum())
            max_error = max(
                max_error,
                float(np.abs(s.visible_close[valid] - s.target[valid, 0]).max()),
            )
    assert max_error < 3e-6
    for h, (sid, row) in description_cases(corpus, 2, 128):
        cases.append(
            (2, HORIZONS[h], sid, row, (corpus.shard(sid).trade_day[row] + 3) // 7)
        )
    span = context_weeks(corpus, cases)
    length = max(span, PROTOCOL["comparison"]["development_blocks"]["base_weeks_min"])
    weeks = np.array([r[-1] for r in cases])
    training = addresses(corpus, 0, 0, 1024)
    raw_features = np.stack(
        [flattened(sample(corpus.shard(sid), row, stats)) for sid, row in training]
    )
    x = standardized_input(raw_features, *standard(raw_features))
    eig = np.linalg.eigvalsh(x @ x.T)
    rank = int(np.count_nonzero(eig > max(1e-10, eig[-1] * 1e-12)))
    assert rank >= 768
    balanced = panel_rows(corpus)
    natural = panel_rows(corpus, NATURAL_PANEL)
    return {
        "source_files_hashed": len(manifest["files"]) + 2 * len(manifest["clocks"]),
        "witnessed_extra_price_links_by_minutes": dict(
            zip(map(str, PERIODS), counts.tolist())
        ),
        "reachable_close_queries_checked": linked,
        "max_log_close_oracle_error": max_error,
        "development_mask_spans": dict(mask_regions),
        "longest_scored_input_including_warmup_weeks_ceiling": span,
        "occupied_blocks_by_length": {
            str(k): len(np.unique(weeks // k)) for k in (length, 2 * length)
        },
        "balanced_panel_class_counts": dict(Counter(r["truth"] for r in balanced)),
        "natural_panel_class_counts": dict(Counter(r["truth"] for r in natural)),
        "pca_training_endpoints": len(training),
        "pca_training_rank": rank,
        "real_neural_executions": 0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("raw", "cache", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    json_file(args.output, audit(args.raw, args.cache))
