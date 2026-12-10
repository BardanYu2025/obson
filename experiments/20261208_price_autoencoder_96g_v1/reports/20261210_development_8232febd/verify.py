"""Recount the returned prices and receipts. No checkpoint or neural network is loaded."""

import argparse
from collections import defaultdict
from datetime import datetime, timedelta, timezone
import gzip
import hashlib
import io
import json
import re
import tarfile
from pathlib import Path, PurePosixPath

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.fft import dct, idct

REPORT = Path(__file__).resolve().parent
EXPERIMENT = REPORT.parents[1]
ARCHIVE = "8232febd66d3cf22b3ca9a3c1025d82fb0322a5aafab34d13ef9fbd89ff3e5a5"
RELEASE_COMMIT = "bfb7e5e4872b52b43d8a1028d1833229b6491901"
SEEDS = (42, 43)
PERIODS = (1, 5, 15)
BANDS = ((0, 0), (1, 16), (17, 64), (65, 256), (257, 511))
PRICES = ("open", "high", "low", "close")
TZ = timezone(timedelta(hours=8))


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def read_archive(file):
    members, times, names = {}, {}, set()
    with tarfile.open(fileobj=file, mode="r:gz") as archive:
        for member in archive:
            name = member.name
            path = PurePosixPath(name)
            assert (
                not path.is_absolute()
                and ".." not in path.parts
                and name == path.as_posix()
            )
            assert name not in names and (member.isfile() or member.isdir())
            names.add(name)
            if member.isfile():
                members[name] = archive.extractfile(member).read()
                times[name] = member.mtime
    return members, times


def load_package(path):
    with path.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == ARCHIVE
        stream.seek(0)
        outer, mtimes = read_archive(stream)
    inner_name = "download/development-review.tar.gz"
    receipt = json.loads(outer[inner_name + ".json"])
    blob = outer.pop(inner_name)
    assert receipt["bytes"] == len(blob) and receipt["sha256"] == digest(blob)
    inner, _ = read_archive(io.BytesIO(blob))
    assert receipt["members"] == {name: digest(value) for name, value in inner.items()}
    assert inner["release.json"] == (EXPERIMENT / "release.json").read_bytes()
    seal = json.loads(inner["release.json"])
    for name, expected in (seal["files"] | seal["reports_at_release"]).items():
        assert digest((EXPERIMENT / name).read_bytes()) == expected
    plan = json.loads(inner["plan.json"])
    ident = json.loads(inner["decision.json"])["identity"]
    assert ident["release_commit"] == RELEASE_COMMIT and ident["release"] == digest(
        inner["release.json"]
    )
    assert (
        ident["plan_sha256"] == digest(inner["plan.json"])
        and plan["training_steps"] == 32768
    )
    assert plan["preflight_sha256"] == digest(inner["preflight.json"])
    assert plan["clock_sha256"] == digest(inner["wall-clock.json"])
    qualified = json.loads((EXPERIMENT / "configs/qualified.json").read_text())
    assert qualified["qualification_sha256"] == digest(inner["qualification.json"])
    assert qualified["catalog_sha256"] == ident["catalog"]
    weights = {}
    for seed in SEEDS:
        weights[str(seed)] = json.loads(outer[f"download/seed-{seed}.tar.gz.json"])
        complete = json.loads(inner[f"seed-{seed}/complete.json"])
        assert complete["checkpoint"] == weights[str(seed)]["checkpoint"]
        assert (
            weights[str(seed)]["clean_cuda_restore"]
            and not weights[str(seed)]["off_instance_receipt"]
        )
        for name, expected in complete["outputs"].items():
            assert digest(inner[f"seed-{seed}/{name}"]) == expected
    clock = json.loads(inner["wall-clock.json"])
    completion = mtimes[inner_name + ".json"]
    assert (
        clock["start_unix"] < plan["planned_unix"] < completion < clock["deadline_unix"]
    )
    return (
        inner,
        outer,
        {
            "outer_filename": path.name,
            "outer_sha256": ARCHIVE,
            "outer_bytes": path.stat().st_size,
            "review": {k: receipt[k] for k in ("file", "sha256", "bytes")},
            "verified_review_members": len(inner),
            "release_identity": ident,
            "seed_packages": weights,
            "complete_receipt_shanghai": datetime.fromtimestamp(
                completion, TZ
            ).isoformat(),
            "hours_launch_to_review_receipt_mtime": (completion - clock["start_unix"])
            / 3600,
            "preflight_and_setup_minutes": (plan["planned_unix"] - clock["start_unix"])
            / 60,
            "preflight_plan_estimated_hours_after_lock": plan[
                "two_seed_seconds_by_tier_including_reserve"
            ]["32768"]
            / 3600,
        },
    )


def arrays(inner, seed, period):
    with np.load(
        io.BytesIO(inner[f"seed-{seed}/prices-{period}.npz"]), allow_pickle=False
    ) as f:
        return {k: f[k] for k in f.files}


def source_truth(raw, datasets):
    source = json.loads(
        gzip.decompress((EXPERIMENT / "configs/sources.json.gz").read_bytes())
    )
    files = defaultdict(list)
    for f in source["files"]:
        files[f["contract"]].append(f)
    contracts = set().union(*(np.unique(z["contract"]) for z in datasets.values()))
    checked = {}
    for contract in sorted(contracts):
        chunks = []
        for f in files[contract]:
            data = (raw / f["path"]).read_bytes()
            assert digest(data) == f["sha256"]
            checked[f["path"]] = f["sha256"]
            tab = pq.read_table(
                pa.BufferReader(data), columns=["datetime_nano", *PRICES]
            )
            mins = tab["datetime_nano"].to_numpy() // 60_000_000_000 + 480
            chunks.append((mins, np.column_stack([tab[k].to_numpy() for k in PRICES])))
        clock = np.concatenate([x[0] for x in chunks])
        values = np.concatenate([x[1] for x in chunks])
        order = np.argsort(clock, kind="stable")
        clock, values = clock[order], values[order]
        duplicates = np.flatnonzero(np.diff(clock) == 0)
        np.testing.assert_array_equal(values[duplicates], values[duplicates + 1])
        for period, z in datasets.items():
            mask = z["contract"] == contract
            if not mask.any():
                continue
            minute_times = z["time"][mask, :, None] + np.arange(period)
            indices = np.searchsorted(clock, minute_times)
            np.testing.assert_array_equal(clock[indices], minute_times)
            bars = values[indices]
            native = np.stack(
                [
                    bars[:, :, 0, 0],
                    bars[..., 1].max(2),
                    bars[..., 2].min(2),
                    bars[:, :, -1, 3],
                ],
                axis=-1,
            )
            np.testing.assert_array_equal(native, z["true"][mask])
    return {
        "contracts": len(contracts),
        "verified_raw_parquets": len(checked),
        "checked_windows": sum(len(z["time"]) for z in datasets.values()),
        "bar_occurrences": sum(z["time"].size for z in datasets.values()),
        "maximum_raw_ohlc_difference": 0.0,
    }


def cache_evidence(cache, datasets, inner, ident):
    catalog_blob = (cache / "catalog.json").read_bytes()
    assert digest(catalog_blob) == ident["catalog"]
    catalog = json.loads(catalog_blob)
    for key, name in (("design", "market-source.json"), ("inputs", "sources.json.gz")):
        assert catalog[key] == digest((EXPERIMENT / "configs" / name).read_bytes())
    with (cache / "bars.bin").open("rb") as stream:
        assert (
            hashlib.file_digest(stream, "sha256").hexdigest() == catalog["bars_sha256"]
        )
    runs = catalog["runs"]
    bars = np.memmap(
        cache / "bars.bin", mode="r", dtype=[("time", "<i4"), ("value", "<f8", 7)]
    )
    blocks = json.loads((EXPERIMENT / "configs/evaluation.json").read_text())[
        "market_block_days"
    ]
    for period, z in datasets.items():
        block_size = int(blocks[str(period)]) * 1440
        for i, (run, offset) in enumerate(z["addresses"]):
            product, contract, native, split, start, n = runs[run]
            assert (product, contract, native, split) == (
                z["product"][i],
                z["contract"][i],
                period,
                "development",
            )
            assert 0 <= offset <= n - 512
            minutes = bars["time"][start + offset : start + offset + 512]
            np.testing.assert_array_equal(minutes, z["time"][i])
            correct_block = int(minutes[-1]) // block_size
            assert correct_block == z["market_block"][i]
            donor, off = z["match"][i]
            inside = False
            if donor >= 0:
                dp, dc, per, ds, loc, size = runs[donor]
                assert (dp, dc, per, ds) == (
                    product,
                    contract,
                    native,
                    split,
                ) and 0 <= off <= size - 512
                lo, hi = bars["time"][[loc + off, loc + off + 511]]
                assert hi < minutes[0] or lo > minutes[-1]
                inside = (
                    int(minutes[0]) // block_size
                    == int(lo) // block_size
                    == int(hi) // block_size
                    == correct_block
                )
            assert bool(z["whole_block"][i]) == inside
    design = json.loads((EXPERIMENT / "configs/design.json").read_text())
    expected = json.loads((EXPERIMENT / "configs/exposure.json").read_text())
    pools = {}
    for period in PERIODS:
        run_ids = np.flatnonzero(
            [r[2] == period and r[3] == "train" and r[5] >= 513 for r in runs]
        )
        cumulative = np.cumsum([runs[i][5] - 512 for i in run_ids])
        pools[period] = run_ids, cumulative
    chain = bytes(32)
    n_by_period = dict.fromkeys(PERIODS, 0)
    for step in range(1, ident["training_steps"] + 1):
        rng = np.random.default_rng([design["split_seed"], step])
        addresses = []
        for i, period in enumerate(PERIODS):
            ids, ends = pools[period]
            count = sum((step + j) % 3 == i for j in range(16))
            n_by_period[period] += count
            ordinal = rng.integers(ends[-1], size=count)
            indices = ends.searchsorted(ordinal, side="right")
            offsets = ordinal - np.where(
                indices > 0, ends[np.maximum(0, indices - 1)], 0
            )
            addresses.extend(zip(ids[indices], offsets))
        rng.shuffle(addresses)
        chain = hashlib.sha256(
            chain + np.array(addresses, dtype=">u4").tobytes()
        ).digest()
        if step % 256 == 0:
            assert chain.hex() == expected[str(step)]
    probe = json.loads(inner["fit-control.json"])
    assert (
        probe["train_pairs"]
        == json.loads((EXPERIMENT / "configs/probe.json").read_text())["pairs"]
    )
    assert len({runs[i][0] for i, _ in probe["train_pairs"]}) == 4
    assert all(
        runs[i][2:4] == [1, "train"] and 0 <= off <= runs[i][5] - 513
        for i, off in probe["train_pairs"]
    )
    a = probe["after"]["correct_state"]
    rotated = probe["after"]["rotated_state"]
    before = probe["before"]["correct_state"]
    checks = {
        "price_better_than_initial_and_rotated": a["price_mae_bp"]
        < min(rotated["price_mae_bp"], before["price_mae_bp"]),
        "both_turn_classes_readable": all(
            a[k + "_precision"] >= 0.55 and a[k + "_recall"] >= 0.5
            for k in ("peak", "valley")
        ),
        "recall_better_than_rotated": all(
            a[k + "_recall"] > rotated[k + "_recall"] for k in ("peak", "valley")
        ),
    }
    assert (
        checks == probe["seen_window_checks"]
        and all(checks.values()) == probe["seen_window_fit"]
    )
    return {
        "bars_sha256": catalog["bars_sha256"],
        "final_exposure_sha256": chain.hex(),
        "milestones": len(expected),
        "address_pairs_per_seed_by_period": n_by_period,
        "window_exposures_per_seed": 2 * sum(n_by_period.values()),
        "all_development_donor_blocks_recounted": True,
    }


def dct_control(ohlc):
    o, h, low, c = np.moveaxis(ohlc, -1, 0)
    fields = (
        np.stack(
            [
                np.log(c / o[:, :1]),
                np.log(c / o),
                np.log(h / np.maximum(o, c)),
                np.log(np.minimum(o, c) / low),
            ],
            -1,
        )
        * 1e4
    )
    blocks = fields.reshape(-1, 64, 8, 4)
    coefs = dct(blocks, axis=2, norm="ortho").astype(np.float32)
    coefs[:, :, 3:] = 0
    f = idct(coefs.astype(float), axis=2, norm="ortho").reshape(-1, 512, 4)
    cl, body, upper, lower = np.moveaxis(f, -1, 0)
    cl[:, 0] = body[:, 0]
    op = cl - body
    levels = np.stack(
        [
            op,
            np.maximum(op, cl) + np.maximum(upper, 0),
            np.minimum(op, cl) - np.maximum(lower, 0),
            cl,
        ],
        -1,
    )
    return o[:, :1, None] * np.exp(levels / 1e4)


def shapes(prices):
    o, h, low, c = np.moveaxis(prices, -1, 0)
    return (
        np.stack([(h - np.maximum(o, c)) / o, (np.minimum(o, c) - low) / o], -1) * 1e4
    )


def turning(prices, threshold):
    c = prices[..., 3]
    if threshold:
        steps = np.diff(np.log(c), axis=1) * 1e4
        up, down = steps > threshold, steps < -threshold
    else:
        up, down = c[:, 1:] > c[:, :-1], c[:, 1:] < c[:, :-1]
    peak = np.pad(up[:, :-1] & down[:, 1:], ((0, 0), (1, 1)))
    valley = np.pad(down[:, :-1] & up[:, 1:], ((0, 0), (1, 1)))
    flat = np.pad(~(up | down)[:, :-1] | ~(up | down)[:, 1:], ((0, 0), (1, 1)))
    trend = ~(peak | valley | flat)
    trend[:, (0, -1)] = False
    return peak, valley, flat, trend


def ratio(a, b):
    return float(a / b) if b else None


def score_band(truth, pred, band, threshold):
    begin, end = 511 - band[1], 512 - band[0]
    t, y = truth[:, begin:end], pred[:, begin:end]
    errors = np.abs(y - t) / t * 1e4
    each = errors.mean(axis=(0, 1))
    count = t.shape[0] * t.shape[1]
    four = int((errors.max(2) <= 5).sum())
    wick_error = abs(shapes(t) - shapes(y)).mean((0, 1))
    score = dict(zip((name + "_mae_bp" for name in PRICES), map(float, each)))
    score.update(
        n=count,
        four=four,
        four_hit_rate=four / count,
        price_mae_bp=float(each.mean()),
        upper_mae_bp=float(wick_error[0]),
        lower_mae_bp=float(wick_error[1]),
    )
    for deadband in (threshold, 0.0):
        peak, valley, flat, trend = (x[:, begin:end] for x in turning(truth, deadband))
        pp, pv, _, _ = (x[:, begin:end] for x in turning(pred, deadband))
        events = {}
        for name, actual, calls in (("peak", peak, pp), ("valley", valley, pv)):
            n, called, hits = (
                int(actual.sum()),
                int(calls.sum()),
                int((actual & calls).sum()),
            )
            events.update(
                {
                    name: n,
                    "called_" + name: called,
                    "hit_" + name: hits,
                    name + "_recall": ratio(hits, n),
                    name + "_precision": ratio(hits, called),
                }
            )
        for name, group in (("flat", flat), ("trend", trend)):
            events[name + "_false_rate"] = ratio(((pp | pv) & group).sum(), group.sum())
        if deadband:
            score.update(events)
        else:
            score["strict_quote_order"] = events
    return score, errors.sum((1, 2))


def check_values(actual, expected):
    for k, v in actual.items():
        if isinstance(v, dict):
            check_values(v, expected[k])
        elif v is None:
            assert expected[k] is None, k
        else:
            np.testing.assert_allclose(v, expected[k], rtol=2e-9, atol=1e-9, err_msg=k)


def compare(errors, block):
    labels = np.unique(block)
    draw = np.random.default_rng(704).integers(len(labels), size=(999, len(labels)))
    totals = {
        k: np.array([err[block == g].sum() for g in labels])
        for k, err in errors.items()
    }
    ratios = {}
    for name in ("flat", "dct", "shuffle"):
        rel = 1 - totals["state"][draw].sum(1) / totals[name][draw].sum(1)
        ratios[name] = {
            "gain": float(1 - totals["state"].sum() / totals[name].sum()),
            "lower95": float(np.quantile(rel, 0.025)),
        }
    return ratios


def verdict(scores, comparisons, typical_error, zero_error):
    state = scores["state"]
    price = max(state[k + "_mae_bp"] for k in PRICES) <= 15 and all(
        v["gain"] >= 0.05 and v["lower95"] > 0 for v in comparisons.values()
    )
    wicks = all(
        state[k] <= min(3, typical_error[i], zero_error[i])
        and state[k] < min(scores["dct"][k], scores["shuffle"][k])
        for i, k in enumerate(("upper_mae_bp", "lower_mae_bp"))
    )
    turn = all(
        state[k] >= 64
        and (state[k + "_recall"] or 0) >= 0.5
        and (state[k + "_precision"] or 0) >= 0.55
        and all(
            (state[k + "_recall"] or 0) > (scores[name][k + "_recall"] or 0)
            and (state[k + "_precision"] or 0) >= (scores[name][k + "_precision"] or 0)
            for name in ("shuffle", "dct")
        )
        for k in ("peak", "valley")
    )
    turn = turn and all(
        state[g] is not None and state[g] <= 0.15
        for g in ("flat_false_rate", "trend_false_rate")
    )
    return {"price": bool(price), "wicks": bool(wicks), "turn": bool(turn)}


def rescaling_limit(truth, pred, threshold):
    # A monotone remapping may change a move's size, but preserves its sign and center.
    true_events = turning(truth, threshold)
    possible = turning(pred, 0.0)
    result = {}
    for name, actual, candidate in zip(
        ("peak", "valley"), true_events[:2], possible[:2]
    ):
        actual = actual[:, 255:447]
        candidate = candidate[:, 255:447]
        hits = int((actual & candidate).sum())
        result[name] = {
            "actual": int(actual.sum()),
            "possible_hits": hits,
            "maximum_recall": hits / int(actual.sum()),
        }
    return result


def objective_on_quotes(truth, series, threshold):
    # Post-hoc arithmetic: use the frozen loss on full paired development windows.
    scale = np.array(
        json.loads((EXPERIMENT / "configs/scales.json").read_text())["scales_log_bp"]
    )

    def fields(q):
        o, h, low, c = np.moveaxis(q, -1, 0)
        return 1e4 * np.stack(
            (
                np.log(c / o[:, :1]),
                np.log(c / o),
                np.log(h / np.maximum(o, c)),
                np.log(np.minimum(o, c) / low),
            ),
            -1,
        )

    def huber(error):
        magnitude = abs(error)
        return np.where(magnitude < 1, 0.5 * magnitude**2, magnitude - 0.5)

    actual = fields(truth)
    true_move = np.diff(actual[..., 0], axis=1)
    centers = np.logical_or(*turning(truth, threshold)[:2])
    edges = centers[:, :-1] | centers[:, 1:]
    turn_n = edges.sum(1)
    other_n = (~edges).sum(1)
    result = {}
    for tag, q in series.items():
        pred = fields(q)
        errors = huber((pred - actual) / scale[:4])
        move = np.diff(pred[..., 0], axis=1)
        residual = huber((move - true_move) / scale[4])
        margin = (abs(true_move) + threshold) / 2
        penalty = np.maximum(margin - np.sign(true_move) * move, 0) / scale[4]
        turn = ((0.75 * residual + 0.25 * penalty) * edges).sum(1) / np.maximum(
            turn_n, 1
        )
        other = (residual * ~edges).sum(1) / np.maximum(other_n, 1)
        edge = np.where(
            turn_n == 0, other, np.where(other_n == 0, turn, (turn + other) / 2)
        )
        parts = (
            float(errors[..., 0].mean()),
            float(errors[..., 1:].mean()),
            float(edge.mean()),
        )
        result[tag] = dict(zip(("path", "shape", "edges"), parts))
        result[tag]["equal_weight_total"] = float(np.mean(parts))
    return result


def recount(z, official, panel, period, threshold):
    for name, fixed in (
        ("addresses", "addresses"),
        ("market_block", "blocks"),
        ("whole_block", "inside"),
    ):
        np.testing.assert_array_equal(z[name], panel[fixed])
    np.testing.assert_array_equal(z["match"], [a or [-1, -1] for a in panel["donors"]])
    keep = z["whole_block"]
    blocks = z["market_block"][keep]
    truth = z["true"][keep]
    pred = {n: z[n][keep] for n in ("state", "shuffle", "dct")}
    pred["flat"] = np.broadcast_to(truth[:, :1, :1], truth.shape)
    assert np.isfinite(list(pred.values())).all() and (truth > 0).all()
    for y in pred.values():
        assert (y[..., 1] >= np.maximum(y[..., 0], y[..., 3])).all()
        assert (y[..., 2] <= np.minimum(y[..., 0], y[..., 3])).all()
        np.testing.assert_allclose(y[:, 0, 0], truth[:, 0, 0], rtol=1e-12)
    table = {}
    for band in (*BANDS, (0, 511), (200, 200)):
        label = f"{band[0]}-{band[1]}"
        scores, errors = {}, {}
        for tag, y in pred.items():
            scores[tag], errors[tag] = score_band(truth, y, band, threshold)
        cell = {"models": scores}
        if band in BANDS:
            ref = official["bands"][label]
            assert (
                ref["status"] == "scored"
                and ref["matched_windows"] == len(truth)
                and ref["market_blocks"] == len(np.unique(blocks))
            )
            for k, v in scores.items():
                check_values(v, ref["paired_baselines"][k])
            compare_result = compare(errors, blocks)
            check_values(compare_result, ref["comparisons"])
            local_wicks = shapes(truth[:, 511 - band[1] : 512 - band[0]])
            zero = np.abs(local_wicks).mean((0, 1))
            typical = np.abs(local_wicks - official["typical_wicks_bp"]).mean((0, 1))
            flags = verdict(scores, compare_result, typical, zero)
            assert all(ok == ref[k] for k, ok in flags.items())
            cell.update(checks=flags, comparisons=compare_result)
        elif band == (0, 511):
            for k, v in scores.items():
                check_values(v, official["whole_window_paired"][k])
        table[label] = cell
    leg_metrics = {}
    for tag, prices in {"true": truth, **pred}.items():
        moves = np.diff(np.log(prices[:, 254:448, 3]), axis=1) * 1e4
        leg_metrics[tag] = {
            "adjacent_legs": moves.size,
            "median_abs_legs_log_bp": float(np.median(abs(moves))),
            "over_deadband": int((abs(moves) > threshold).sum()),
        }
    return {
        "period_minutes": period,
        "total_windows": len(keep),
        "paired_windows": len(truth),
        "market_blocks": len(np.unique(blocks)),
        "paired_products": len(set(z["product"][keep])),
        "paired_contracts": len(set(z["contract"][keep])),
        "start_shanghai": str(z["time"][keep].min().astype("datetime64[m]")),
        "end_shanghai": str(z["time"][keep].max().astype("datetime64[m]")),
        "bands": table,
        "primary_legs": leg_metrics,
        "primary_monotone_rescaling_bound": rescaling_limit(
            truth, pred["state"], threshold
        ),
        "posthoc_full_window_training_objective": objective_on_quotes(
            truth, pred, threshold
        ),
    }


def training(inner, outer, seed):
    pattern = (
        rf"^seed={seed} step=(\d+)/32768 path_shape_edges=\[([^\]]+)\] grad=(\S+)$"
    )
    logs = re.findall(pattern, outer["babel-price-96g.log"].decode(), re.MULTILINE)
    log = outer["babel-price-96g.log"].decode()
    assert log.count(f"Seed {seed}: 0 -> 32768, micro=16") == 1
    assert [int(x[0]) for x in logs] == [1, *range(32, 32769, 32)]
    rows = np.array(
        [
            [int(st), *map(float, terms.split(",")), float(norm)]
            for st, terms, norm in logs
        ]
    )
    assert np.isfinite(rows).all()
    audits, monitors = {}, {}
    for step in range(256, 32769, 256):
        info = json.loads(outer[f"seed-{seed}/gradients/{step}.json"])
        assert info["distinct_pairs_in_update"] == 16
        assert all(
            np.isfinite(v) and v > 0
            for k, v in info.items()
            if k.endswith("_to_state_norm")
        )
        assert all(np.isfinite(v) for v in info["module_norms"].values())
        audits[step] = info
    for step in (0, 256, 1024, 4096, 8192, 12288, 16384, 24576, 32768):
        monitors[step] = json.loads(inner[f"seed-{seed}/fit/{step}.json"])
    intervals = {}
    for lo, hi in (
        (0, 1024),
        (1024, 8192),
        (8192, 16384),
        (16384, 20480),
        (20480, 24576),
        (24576, 28672),
        (28672, 32768),
    ):
        selected = rows[(rows[:, 0] > lo) & (rows[:, 0] <= hi)]
        intervals[f"{lo + 1}-{hi}"] = {
            "logged": len(selected),
            "above_clip": int((selected[:, -1] > 1).sum()),
            "median_global_norm": float(np.median(selected[:, -1])),
            "median_loss_terms": np.median(selected[:, 1:4], axis=0).tolist(),
        }
    peak = rows[rows[:, -1].argmax()]
    return {
        "logged_steps": len(rows),
        "last_step": int(rows[-1, 0]),
        "last_global_norm": float(rows[-1, -1]),
        "largest_logged_norm": float(peak[-1]),
        "largest_at_step": int(peak[0]),
        "verified_gradient_samples": len(audits),
        "last_audit": audits[32768],
        "intervals": intervals,
        "fixed_training_monitors": monitors,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inner, outer, info = load_package(args.archive)
    diag = json.loads(inner["decision.json"])
    assert (
        not diag["scope"]
        and not diag["final_scored"]
        and diag["primary_one_minute_65_to_256"]["status"] == "joint_gate_not_met"
    )
    panels = json.loads((EXPERIMENT / "configs/panels.json").read_text())["development"]
    threshold = diag["turn_deadband_log_bp"]
    z42 = {p: arrays(inner, 42, p) for p in PERIODS}
    raw_verification = source_truth(args.raw, z42)
    cache_check = cache_evidence(args.cache, z42, inner, diag["identity"])
    scores, fit, example = {}, {}, {}
    example_row, index = 0, 511 - 200
    for seed in SEEDS:
        s = str(seed)
        scores[s] = {}
        official = json.loads(inner[f"seed-{seed}/metrics.json"])
        assert official["60"]["status"] == "no_panel"
        for period in PERIODS:
            z = z42[period] if seed == 42 else arrays(inner, seed, period)
            if seed == 43:
                for key in (
                    "true",
                    "dct",
                    "whole_block",
                    "time",
                    "market_block",
                    "addresses",
                    "match",
                    "contract",
                    "product",
                ):
                    np.testing.assert_array_equal(z[key], z42[period][key])
            else:
                np.testing.assert_allclose(
                    dct_control(z["true"]), z["dct"], rtol=1e-12, atol=0
                )
            scores[s][str(period)] = recount(
                z, official[str(period)], panels[str(period)], period, threshold
            )
        fit[s] = training(inner, outer, seed)
        z = z42[1] if seed == 42 else arrays(inner, 43, 1)
        assert z["whole_block"][example_row]
        example[s] = z["state"][example_row, index].tolist()
    example.update(
        {
            "contract": str(z["contract"][example_row]),
            "panel_row": example_row,
            "lag": 200,
            "position_1based": index + 1,
            "shanghai": str(z["time"][example_row, index].astype("datetime64[m]")),
            "true": z["true"][example_row, index].tolist(),
            "dct": z["dct"][example_row, index].tolist(),
        }
    )
    assert all(
        not any(cell["checks"].values())
        for seed in scores.values()
        for period in seed.values()
        for cell in period["bands"].values()
        if "checks" in cell
    )
    result = {
        "provenance": info,
        "decision": diag,
        "raw_check": raw_verification,
        "exposure_and_donors": cache_check,
        "training": fit,
        "fit_control": json.loads(inner["fit-control.json"]),
        "development": scores,
        "prespecified_one_minute_example": example,
    }
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
