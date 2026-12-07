"""Recount this returned development report from local bars. No model is instantiated."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
DIAGNOSTIC = HERE.parents[1]
PARENT = DIAGNOSTIC.parent / "20261207_single_period_memory_v3"
sys.path.insert(0, str(PARENT))
from src.common import FIELDS, sha  # noqa: E402
from src.data import Market  # noqa: E402
from src.evaluate import matched_windows, paired_coordinates  # noqa: E402

FIELD_NAMES = [
    "body",
    "upper_wick",
    "lower_wick",
    "close_return",
    "volume",
    "oi_change",
]
ARCHIVE_SHA = "85639cd81e7f81278eb4695bad6c6fe0bbe30d34870db91c1d9189f458bbe0c6"


def turns(ohlc, deadband):
    legs = np.diff(np.log(ohlc[..., 3]), axis=-1) * 10000
    up, down = legs > deadband, legs < -deadband
    interior = (up[..., :-1] & down[..., 1:]).astype(int) - (
        down[..., :-1] & up[..., 1:]
    )
    result = np.full(ohlc.shape[:-1], -9)
    result[..., 1:-1] = interior
    return result


def price_fields(ohlc):
    o, h, low, c = np.moveaxis(ohlc, -1, 0)
    r = np.full_like(c, np.nan)
    r[..., 1:] = np.diff(c, axis=-1) / c[..., :-1]
    return 10000 * np.stack(
        ((c - o) / o, (h - np.maximum(o, c)) / o, (np.minimum(o, c) - low) / o, r),
        axis=-1,
    )


def check_source(raw, period, bars, witness):
    sources = witness[str(period)]["source_files"]
    assert len(sources) == 1
    path = raw / sources[0]["path"]
    assert sha(path) == sources[0]["sha256"]
    table = pq.read_table(path, columns=["datetime_nano", *FIELDS])
    minutes = table["datetime_nano"].to_numpy() // 60_000_000_000 + 480
    requested = bars["time"][:, None] + np.arange(period)
    ix = np.searchsorted(minutes, requested)
    np.testing.assert_array_equal(minutes[ix], requested)
    o, h, low, c, volume, oi0, oi1 = [table[k].to_numpy()[ix] for k in FIELDS]
    actual = np.column_stack(
        (o[:, 0], h.max(1), low.min(1), c[:, -1], volume.sum(1), oi0[:, 0], oi1[:, -1])
    )
    np.testing.assert_array_equal(actual, bars["value"])


def check_example(
    blobs,
    prefix,
    suffix,
    seed,
    period,
    bars,
    spec,
    address,
    contract,
    deadband,
    gallery,
):
    name = f"example-seed-{seed}-{period}m"
    html = blobs[name + ".html"].decode()
    assert html.startswith(prefix) and html.endswith(suffix)
    encoded = html[len(prefix) : -len(suffix)]
    assert "<" not in encoded
    g = json.loads(encoded)
    assert (g["seed"], g["period"], g["contract"]) == (seed, period, contract)
    times = bars["time"].astype("datetime64[m]").astype(str)
    np.testing.assert_array_equal(g["times"], times)
    truth = np.asarray(g["true"])
    estimate = np.asarray(g["state"])
    np.testing.assert_array_equal(truth, bars["value"][:, :4])
    for prices, label in ((truth, "truth_turn"), (estimate, "reader_turn")):
        np.testing.assert_array_equal(turns(prices, deadband), g[label])
    observed = np.column_stack(
        (
            price_fields(truth),
            bars["value"][:, 4],
            bars["value"][:, 6] - bars["value"][:, 5],
        )
    )
    np.testing.assert_allclose(
        np.asarray(g["observed_fields"], dtype=float), observed, equal_nan=True
    )
    np.testing.assert_allclose(
        np.asarray(g["reader_fields_bp"], dtype=float),
        price_fields(estimate),
        equal_nan=True,
    )
    previous_scale = np.r_[1.0, truth[:-1, 3] / estimate[:-1, 3]]
    np.testing.assert_allclose(
        estimate * previous_scale[:, None], g["diagnostic_reanchored_ohlc"]
    )
    fields = {
        k: np.asarray(g[k], dtype=float)
        for k in (
            "observed_fields",
            "retrieved_top_mean",
            "hit",
            "wrong_state_hit",
            "grid_bp",
            "reader_fields_bp",
            "wrong_state_grid_bp",
        )
    }
    quotes = {
        "true_": truth,
        "reader_": estimate,
        "diagnostic_reanchored_": np.asarray(g["diagnostic_reanchored_ohlc"]),
    }
    rows = list(csv.DictReader(io.StringIO(blobs[name + ".csv"].decode())))
    assert len(rows) == 512 * 6
    for i, row in enumerate(rows):
        j, f = divmod(i, 6)
        assert (
            int(row["seed"]),
            int(row["period_min"]),
            row["contract"],
            int(row["window_index"]),
        ) == (seed, period, contract, spec["example_index"])
        assert (int(row["run"]), int(row["offset"])) == tuple(address)
        assert (
            int(row["bar_1based"]),
            int(row["lag"]),
            row["time_shanghai"],
            row["field"],
        ) == (j + 1, 511 - j, times[j], FIELD_NAMES[f])
        expected = {k: v[j, f] if f < v.shape[1] else np.nan for k, v in fields.items()}
        expected.update(
            {
                p + k: v[j, c]
                for p, v in quotes.items()
                for c, k in enumerate(FIELDS[:4])
            }
        )
        assert all(
            row[k] == (format(x, ".10g") if np.isfinite(x) else "")
            for k, x in expected.items()
        )
    if gallery:
        (gallery / (name + ".html")).write_text(html)
    j = 511 - 200
    return {
        "contract": contract,
        "time_shanghai": times[j],
        "true_ohlc": truth[j].tolist(),
        "read_ohlc": estimate[j].tolist(),
        "upper_wick_bp": {k: g[k][j][1] for k in fields},
    }


def audit(args):
    protocol = json.loads((DIAGNOSTIC / "configs/protocol.json").read_text())
    deadband = json.loads((PARENT / "configs/evaluation.json").read_text())[
        "turn_deadband_log_bp"
    ]
    witness = json.loads(
        (DIAGNOSTIC / "reports/prescore/raw-example-witness.json").read_text()
    )
    assert sha(args.archive) == ARCHIVE_SHA
    expected = {"summary.json"} | {
        f"example-seed-{s}-{p}m.{ext}"
        for s in protocol["seeds"]
        for p in protocol["panels"]
        for ext in ("csv", "html")
    }
    with tarfile.open(args.archive) as tar:
        assert set(tar.getnames()) == expected and len(tar.getmembers()) == len(
            expected
        )
        assert all(m.isfile() and m.size <= 2_000_000 for m in tar)
        blobs = {name: tar.extractfile(name).read() for name in sorted(expected)}
    summary = json.loads(blobs["summary.json"])
    identity = summary["identity"]
    market = Market(args.cache)
    assert identity["release"] == sha(DIAGNOSTIC / "release.json")
    assert (
        identity["parent"]["release"]
        == sha(PARENT / "release.json")
        == protocol["parent_release_sha256"]
    )
    assert identity["parent"]["catalog"] == market.receipt == protocol["catalog_sha256"]
    assert set(summary["seeds"]) == {str(s) for s in protocol["seeds"]}
    prefix, suffix = (
        (DIAGNOSTIC / "assets/window.html").read_text().split("__WINDOW_DATA__")
    )
    result = {
        "archive_sha256": ARCHIVE_SHA,
        "archive_bytes": args.archive.stat().st_size,
        "identity": identity,
        "steps_each": protocol["steps"],
        "members": {
            name: hashlib.sha256(buf).hexdigest() for name, buf in blobs.items()
        },
        "weights_identified_by_remote_run": {
            s: {k: item[k] for k in ("checkpoint_sha256", "reader_sha256")}
            for s, item in summary["seeds"].items()
        },
        "deadband_log_bp": deadband,
        "periods": {},
    }
    for key, spec in protocol["panels"].items():
        p = int(key)
        panel = market.panel("development", p, spec["windows"])
        matched = matched_windows(market, panel)
        blocks, good = paired_coordinates(market, panel, matched)
        arrays = (panel, [a or (-1, -1) for a in matched], blocks, good)
        for values, pin in zip(
            arrays,
            (
                "addresses_sha256",
                "matches_sha256",
                "blocks_sha256",
                "whole_block_sha256",
            ),
        ):
            assert (
                hashlib.sha256(np.asarray(values, dtype="<i8").tobytes()).hexdigest()
                == spec[pin]
            )
        chosen = [market.get(a, 512) for a, ok in zip(panel, good) if ok]
        truth = np.stack([x["value"][:, :4] for x in chosen])
        actual = turns(truth, deadband)
        previous = np.column_stack((truth[:, 0, 0], truth[:, :-1, 3]))

        def flat_mae(level):
            return float(np.abs(10000 * (level[..., None] / truth - 1)).mean())

        address = panel[spec["example_index"]]
        example = market.get(address, 512)
        check_source(args.raw, p, example, witness)
        rec = {
            "windows": len(chosen),
            "blocks": int(len(np.unique(blocks[good]))),
            "raw_minutes_in_example": 512 * p,
            "flat_window_first_open_mae_bp": flat_mae(truth[:, :1, 0]),
            "flat_true_previous_close_mae_bp": flat_mae(previous),
            "zero_field_mae_bp": dict(
                zip(
                    FIELD_NAMES[:4],
                    np.nanmean(np.abs(price_fields(truth)), axis=(0, 1)).tolist(),
                )
            ),
            "seeds": {},
        }
        for seed in protocol["seeds"]:
            source = summary["seeds"][str(seed)]["periods"][key]
            assert (
                source["all_windows"],
                source["paired_windows"],
                source["blocks"],
            ) == (len(panel), len(chosen), rec["blocks"])
            assert source["price_replay"] == {
                "own_max_error_bp": 0.0,
                "donor_max_error_bp": 0.0,
            }
            assert source["example_index"] == spec["example_index"]
            ages = np.arange(511, -1, -1)
            turn_by_age = {}
            for band, stats in source["age_bands"].items():
                lo, hi = map(int, band.split("-"))
                mask = (lo <= ages) & (ages <= hi)
                classes = stats["turns"]["reader_turn"]
                for label, sign in (("peak", 1), ("valley", -1)):
                    assert classes[label]["actual"] == int(
                        (actual[:, mask] == sign).sum()
                    )
                turn_by_age[band] = classes
            for label in ("peak", "valley"):
                for col in ("actual", "called", "correct"):
                    assert (
                        sum(
                            x[label][col]
                            for k, x in turn_by_age.items()
                            if k != "0-511"
                        )
                        == turn_by_age["0-511"][label][col]
                    )
            for field in FIELD_NAMES:
                count = sum(v[field]["rows"] for v in source["market_blocks"].values())
                assert (
                    count
                    == source["age_bands"]["0-511"]["fields"][field]["all"]["rows"]
                )
            all_bars = source["age_bands"]["0-511"]
            by_age = {}
            for band, item in source["age_bands"].items():
                f = item["fields"]
                by_age[band] = {
                    name: {
                        k: f[name]["all"][k]
                        for k in (
                            "rows",
                            "retrieval_hit",
                            "wrong_state_hit",
                            "window_mode",
                        )
                    }
                    for name in FIELD_NAMES
                }
                for subset in ("long_wick", "zero_wick", "unique_value"):
                    by_age[band]["upper_" + subset] = {
                        k: f["upper_wick"][subset][k]
                        for k in (
                            "rows",
                            "retrieval_hit",
                            "wrong_state_hit",
                            "reader_mae_bp",
                        )
                    }
            rec["seeds"][str(seed)] = {
                "price_replay_max_bp": source["price_replay"],
                "parent_prices_sha256": source["parent_prices_sha256"],
                "one_anchor_mae_bp": all_bars["one_anchor_ohlc_mae_bp"],
                "true_previous_close_mae_bp": all_bars[
                    "diagnostic_prior_close_reanchored_ohlc_mae_bp"
                ],
                "turn_by_age": turn_by_age,
                "field_retrieval_by_age": by_age,
                "fields_all_ages": {f: x["all"] for f, x in all_bars["fields"].items()},
                "turn_reads_all_ages": all_bars["turns"],
                "example_lag200": check_example(
                    blobs,
                    prefix,
                    suffix,
                    seed,
                    p,
                    example,
                    spec,
                    address,
                    market.runs[address[0]][1],
                    deadband,
                    args.gallery,
                ),
            }
        result["periods"][key] = rec
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "cache", "raw", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument(
        "--gallery",
        type=Path,
        help="Existing output directory for the six verified original HTML charts",
    )
    args = cli.parse_args()
    args.output.write_text(
        json.dumps(audit(args), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
