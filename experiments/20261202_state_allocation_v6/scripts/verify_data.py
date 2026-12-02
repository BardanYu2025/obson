"""Independently verify CPU preparation against raw minutes and the final download inventory."""

import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def stamp(nanos):
    return str(np.datetime64(int(nanos // 60_000_000_000 + 480), "m"))


def inventory(root):
    families = {}
    for family, sums in (("main", "SHA256SUMS_main_p0"), ("index", "SHA256SUMS_p3")):
        expected = {}
        for line in (root / "ops" / sums).read_text().splitlines():
            if line.strip() and not line.startswith("#"):
                digest, name = line.split()
                expected[Path(name).stem] = digest
        entries = {}
        for path in sorted((root / family).glob("*.parquet")):
            if sha(path) != expected[path.stem]:
                raise ValueError(f"File differs from delivery SHA {path}")
            times = pq.read_table(path, columns=["datetime_nano"])[
                "datetime_nano"
            ].to_numpy()
            if (np.diff(times) <= 0).any():
                raise ValueError(f"Non-unique or unordered minutes {path}")
            entries[path.stem] = [len(times), stamp(times[0]), stamp(times[-1])]
        assert set(entries) == set(expected)
        families[family] = {
            "rows": sum(v[0] for v in entries.values()),
            "by_product": entries,
        }
    missing = sorted(
        families["main"]["by_product"].keys() - families["index"]["by_product"].keys()
    )
    files = sorted((root / "mapping").glob("*.csv"))
    factors = rows(root / "factor_coverage.csv")
    covered = {(r["product"], r["switch_date"]): r for r in factors}
    missing_factors = []
    mapped = []
    for p in files:
        mapping = rows(p)
        mapped.append(mapping[-1]["date"])
        adj = {r["switch_date"]: r for r in rows(root / "adjust" / p.name)}
        assert set(adj) == {date for product, date in covered if product == p.stem}
        for old, new in zip(mapping, mapping[1:]):
            if new["date"] < "2016-01-01" or old["underlying"] == new["underlying"]:
                continue
            r = adj.get(new["date"])
            if r is None:
                missing_factors.append(
                    [p.stem, new["date"], old["underlying"], new["underlying"]]
                )
            else:
                assert (r["old"], r["new"]) == (old["underlying"], new["underlying"])
                if covered[p.stem, new["date"]]["status"] == "missing_price":
                    assert all(r[k].lower() in ("", "nan") for k in ("diff", "ratio"))
    checkpoint = rows(root / "ops/p2_checkpoint.csv")
    return {
        **families,
        "permanently_missing_index_from_handoff": missing,
        "mapping_files": len(files),
        "last_mapping_dates": sorted(set(mapped)),
        "adjust_files": len(list((root / "adjust").glob("*.csv"))),
        "factor_rows": len(factors),
        "factor_status": dict(Counter(r["status"] for r in factors)),
        "missing_price_by_product": dict(
            Counter(r["product"] for r in factors if r["status"] == "missing_price")
        ),
        "mapped_rolls_outside_factor_ledger_since_2016": missing_factors,
        "registered_month_windows": len(
            rows(root / "month_contracts/window_registry.csv")
        ),
        "source_empty_windows": sum(
            r["reason"] in {"empty", "empty_pre_2016"} and r["rows"] == "0"
            for r in checkpoint
        ),
        "static_metadata_rows": len(rows(root / "metadata/futures_symbol_info.csv")),
    }


def verify(raw, cache, manifest):
    counts = defaultdict(Counter)
    totals = Counter()
    month_end = {}
    for product in sorted(manifest["clocks"]):
        mapping = rows(raw / "mapping" / (product + ".csv"))
        days = np.array([r["date"] for r in mapping], dtype="datetime64[D]").astype(int)
        codes = np.array([r["underlying"] for r in mapping])
        clock = (
            pq.read_table(
                raw / "main" / (product + ".parquet"), columns=["datetime_nano"]
            )[0].to_numpy()
            // 60_000_000_000
            + 480
        )
        for rec in (r for r in manifest["files"] if r["product"] == product):
            path = cache / f"s{rec['id']:04d}"
            grid, flags, stored_day = (
                np.load(path / (name + ".npy"))
                for name in ("time", "flags", "trade_day")
            )
            table = pq.read_table(
                raw / rec["path"],
                columns=[
                    "datetime_nano",
                    "open",
                    "high",
                    "low",
                    "close",
                    "volume",
                    "open_oi",
                    "close_oi",
                ],
            )
            t, o, h, low, c, v, oi0, oi1 = (col.to_numpy() for col in table.columns)
            grid_raw = t // 60_000_000_000 + 480
            at = np.searchsorted(grid, grid_raw)
            assert np.array_equal(grid[at], grid_raw)
            raw_fields = np.column_stack((o, h, low, c, v, oi0, oi1))
            civil, hm = np.divmod(grid, 1440)
            evening = (hm >= 1260) | (hm < 150)
            # lower_bound on the first possible trading date; weekends/holidays come from mapping.
            earliest = civil + (hm >= 1260)
            ix = np.searchsorted(days, earliest)
            k = np.minimum(ix, len(days) - 1)
            day = np.where(
                (ix < len(days)) & (evening | (days[k] == civil)), days[k], -1
            )
            np.testing.assert_array_equal(stored_day, day)
            pad = (
                (v == 0) & (h == low) & (oi0 == oi1) & np.isfinite(oi0) & np.isfinite(h)
            )
            ok_source = (
                ~pad
                & np.isfinite(raw_fields[:, :4]).all(1)
                & (low > 0)
                & (low <= np.minimum(o, c))
                & (np.maximum(o, c) <= h)
                & (day[at] >= 0)
            )
            ok = np.zeros(len(grid), bool)
            ok[at] = ok_source
            minute = np.load(path / "1.npy")["v"]
            np.testing.assert_array_equal(np.isfinite(minute[:, 3]), ok)
            np.testing.assert_array_equal(minute[at[ok_source]], raw_fields[ok_source])
            assert np.isnan(minute[~ok]).all()
            end = max(month_end.get(product, ""), stamp(t[-1]))
            month_end[product] = end
            last, now = grid[:-1], grid[1:]
            left, right = np.searchsorted(clock, last), np.searchsorted(clock, now)
            fin = rec["symbol"].startswith("CFFEX.")
            daybreak = (hm[:-1] == 689) & (hm[1:] == (780 if fin else 810))
            if not fin:
                daybreak |= (hm[:-1] == 614) & (hm[1:] == 630)
            witnessed = (
                (right < len(clock))
                & (left < len(clock))
                & (right == left + 1)
                & (clock[np.minimum(left, len(clock) - 1)] == last)
                & (clock[np.minimum(right, len(clock) - 1)] == now)
            )
            link = (
                ok[:-1]
                & ok[1:]
                & (codes[k[:-1]] == codes[k[1:]])
                & (
                    (now == last + 1)
                    | (witnessed & (civil[:-1] == civil[1:]) & daybreak)
                )
            )
            idx = np.arange(len(grid))
            first = np.maximum.accumulate(np.where(np.r_[True, ~link], idx, 0))
            part = np.searchsorted(
                np.array(
                    ["2022-10-01", "2023-01-01", "2026-09-12T03:01"],
                    dtype="datetime64[m]",
                ).astype(int),
                grid,
                side="right",
            )
            part += 4 * int(product in {"IF", "SA", "lh", "sn", "OI"})
            np.testing.assert_array_equal(part, flags[:, 0])
            split_start = np.maximum.accumulate(
                np.where(np.r_[True, np.diff(part) != 0], idx, 0)
            )
            pure = ok.copy()
            for p, cap in ((1, 256), (5, 128), (15, 64), (60, 64)):
                view = np.load(path / f"{p}.npy", mmap_mode="r")
                if len(view):
                    n = np.searchsorted(view["b"], idx, side="right")
                    pure &= (n == 0) | (
                        view["a"][
                            np.minimum(np.maximum(0, n - cap - 65), len(view) - 1)
                        ]
                        >= split_start
                    )
            np.testing.assert_array_equal(pure, flags[:, 1])
            # A later 8-minute run has a non-overlapping earlier run iff its
            # start lies after the earliest eligible first run ends.
            intraminute = np.r_[False, link & (now == last + 1)]
            start_of_run = np.maximum.accumulate(np.where(~intraminute, idx, 0))
            start8 = np.flatnonzero(ok & (idx - start_of_run >= 7)) - 7
            window_left = np.maximum(idx - 255, split_start)
            first8 = np.searchsorted(start8, window_left)
            end8 = np.r_[start8 + 7, len(idx) + 8]
            second8 = np.searchsorted(start8, end8[first8] + 1)
            np.testing.assert_array_equal(pure & (end8[second8] < idx), flags[:, 2])
            clean_run = idx - np.maximum(first, split_start) + 1
            direction = pure & (clean_run >= 65)
            close = minute[:, 3]
            changed = np.r_[True, close[1:] != close[:-1]]
            latest_change = np.maximum.accumulate(np.where(changed, idx, 0))
            order = pure & (clean_run >= 37) & (idx - latest_change < 36)
            quantity_bad = ~np.isfinite(minute[:, 4:]).all(1)
            last_bad = np.maximum.accumulate(np.where(quantity_bad, idx, -1))
            desc = pure & (clean_run >= 257) & (idx - last_bad >= 256)
            d16 = pure & (clean_run >= 17) & (idx - last_bad >= 16)
            d64 = pure & (clean_run >= 65) & (idx - last_bad >= 64)
            for oracle, column in (
                (order, 4),
                (direction, 5),
                (desc, 3),
                (d16, 6),
                (d64, 7),
            ):
                np.testing.assert_array_equal(
                    oracle, flags[:, column], err_msg=rec["path"]
                )
            ends = np.flatnonzero(direction)
            logc = np.log(close)
            if len(ends):
                travel = np.convolve(np.abs(np.diff(logc)), np.ones(64), mode="valid")[
                    ends - 64
                ]
                net = logc[ends] - logc[ends - 64]
                cls = np.where(
                    (travel > 0) & (2 * net >= travel),
                    1,
                    np.where((travel > 0) & (-2 * net >= travel), -1, 0),
                )
            for split in np.unique(part):
                keep = part == split
                record = counts[f"{int(split)}/{product}"]
                for name, value in zip(
                    (
                        "clean",
                        "mask",
                        "description",
                        "order",
                        "direction",
                        "desc16",
                        "desc64",
                    ),
                    flags[keep, 1:].sum(0),
                ):
                    record[name] += int(value)
                record["consecutive_256_including_current_after_purge"] += int(
                    np.sum(keep & pure & (clean_run >= 256))
                )
                if len(ends):
                    record.update(
                        {
                            name: int(np.sum((part[ends] == split) & (cls == code)))
                            for code, name in [(-1, "down"), (0, "middle"), (1, "up")]
                        }
                    )
            totals.update(json.loads((path / "receipt.json").read_text())["quality"])
            assert (
                int(pad.sum())
                == json.loads((path / "receipt.json").read_text())["quality"][
                    "source_padded"
                ]
            )
    by_split = defaultdict(Counter)
    for key, values in counts.items():
        by_split[key.split("/")[0]].update(values)
    return {
        "month_files": len(manifest["files"]),
        "quality": dict(totals),
        "month_last_by_product": month_end,
        "by_split": dict(by_split),
        "by_split_product": dict(counts),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data-root", "cache", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    experiment = Path(__file__).resolve().parents[1]
    manifest = json.loads(
        gzip.decompress((experiment / "configs/snapshot.json.gz").read_bytes())
    )
    result = {
        "inventory": inventory(args.data_root),
        "eligibility": verify(args.data_root, args.cache, manifest),
        "release_sha256": sha(experiment / "release.json"),
        "coverage_sha256": sha(args.cache / "coverage.json"),
        "catalogue_sha256": sha(args.cache / "catalogue.json"),
        "scales_sha256": sha(args.cache / "scales.json"),
        "model_runs": 0,
    }
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(
            result, f, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False
        )
        f.write("\n")
