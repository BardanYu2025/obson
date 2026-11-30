"""CPU-only audit of horizon labels against raw Parquet and prefix invariance."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq

from src.common import DESCRIPTION_POOLS, HORIZONS, json_file
from src.dataset import FIELDS, Shard, make_shard, snapshot
from src.metrics import description_cases
from src.panel import panel_rows
from src.run import ready_data
from src.views import sample, spans_for_mask


def raw_clock(table):
    return table["datetime_nano"].to_numpy() // 60_000_000_000 + 480


def audit(raw, cache):
    corpus, stats = ready_data(cache)
    sources = {r["id"]: r for r in snapshot()["files"]}
    checks = []
    prefixes = []
    for product in sorted({g[1] for g in corpus.groups if g[4] == 0}):
        with (raw / "mapping" / (product + ".csv")).open(encoding="utf-8-sig") as file:
            mapping = list(csv.DictReader(file))
        days = np.array([r["date"] for r in mapping], dtype="datetime64[D]").astype(int)
        names = np.array([r["underlying"] for r in mapping])
        regimes = np.cumsum(np.r_[True, names[1:] != names[:-1]])
        clock = raw_clock(
            pq.read_table(
                raw / "main" / (product + ".parquet"), columns=["datetime_nano"]
            )
        )
        groups = [g for g in corpus.groups if g[1] == product]
        for split in (0, 1, 2):
            for h, pool in zip(HORIZONS, DESCRIPTION_POOLS):
                matches = [g for g in groups if g[4] == split and g[7 + pool]]
                if not matches:
                    continue
                g = max(matches, key=lambda r: r[7 + pool])
                sid = g[0]
                rows = corpus.positions(sid, g[5], g[6], pool)
                end = int(rows[len(rows) // 2])
                sh = corpus.shard(sid)
                rec = sources[sid]
                table = pq.read_table(
                    raw / rec["path"], columns=["datetime_nano", *FIELDS]
                )
                t = raw_clock(table)
                values = np.column_stack([table[k].to_numpy() for k in FIELDS]).astype(
                    float
                )
                selected = sh.time[end - h : end + 1]
                take = np.searchsorted(t, selected)
                np.testing.assert_array_equal(t[take], selected)
                prices = values[take, 3]
                logp = np.log(prices)
                returns = np.diff(logp)
                net = logp[-1] - logp[0]
                travel = sum(abs(returns))
                drawdown = max(
                    float(max(logp[: i + 1]) - logp[i]) for i in range(len(logp))
                )
                h_index = HORIZONS.index(h)
                expected = [
                    net,
                    abs(net) / travel if travel else 0,
                    np.sqrt(sum(returns**2)),
                    drawdown,
                    np.log1p(sum(values[take[1:], 4])),
                    np.arcsinh(
                        (values[take[-1], 6] - values[take[1], 5])
                        / stats["desc_delta"][h_index]
                    ),
                ]
                s = sample(sh, end, stats)
                np.testing.assert_allclose(
                    s.desc[6 * h_index : 6 * h_index + 6],
                    expected,
                    atol=1e-12,
                    rtol=1e-12,
                )
                checks.append([product, split, h])
                if split != 0 or h != 64:
                    continue
                keep = t <= sh.time[end]
                clipped_rec = {
                    k: v
                    for k, v in rec.items()
                    if k not in {"first_trade_date", "last_trade_date"}
                }
                with TemporaryDirectory(dir=cache) as tmp:
                    folder = Path(tmp) / "prefix"
                    make_shard(
                        folder,
                        clipped_rec,
                        t[keep],
                        values[keep],
                        clock[clock <= sh.time[end]],
                        days,
                        regimes,
                    )
                    pref = Shard(folder)
                    assert pref.time[-1] == sh.time[end] and len(pref.time) == end + 1
                    for hidden in (
                        (),
                        spans_for_mask(sh, end, np.random.default_rng(723)),
                    ):
                        before = sample(pref, end, stats, hidden)
                        full = sample(sh, end, stats, hidden)
                        for key in (
                            "x",
                            "context",
                            "geom",
                            "valid",
                            "period",
                            "query",
                            "block",
                            "slot",
                            "previous",
                            "current",
                            "target",
                            "facts",
                            "desc",
                        ):
                            np.testing.assert_array_equal(
                                getattr(before, key), getattr(full, key)
                            )
                prefixes.append(product)
    return {
        "raw_six_target_windows": len(checks),
        "raw_checked_products_by_split_and_horizon": {
            str(split): {
                str(h): sum(a[1:] == [split, h] for a in checks) for h in HORIZONS
            }
            for split in (0, 1, 2)
        },
        "complete_and_masked_prefix_replays": 2 * len(prefixes),
        "prefix_products": prefixes,
        "paired_development_examples_per_horizon": [
            sum(k == j for k, _ in description_cases(corpus, 2, 128)) for j in range(3)
        ],
        "validated_direction_panel": len(panel_rows(corpus)),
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
