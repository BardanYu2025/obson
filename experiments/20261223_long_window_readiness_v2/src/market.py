"""Construct full native-period runs from verified raw minutes, before model work."""

import csv
import gzip
import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .calendar import boundaries, session_spans, trading_calendar

from .identity import ROOT, sha, read, CFG

FIELDS = ("open", "high", "low", "close", "volume", "open_oi", "close_oi")
MARKET = read(ROOT / "configs/market-source.json")
SOURCE = read(ROOT / "configs/binding.json")
SPLITS = ("train", "calibration", "development")
BAR = np.dtype([("time", "<i4"), ("value", "<f8", 7)])


def checked(path, expected):
    import hashlib

    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Source identity mismatch: {path}")
    return raw


def wall(table):
    ns = table["datetime_nano"].to_numpy()
    times = ns // 60_000_000_000 + 480
    stated = pc.cast(table["datetime"], pa.timestamp("s")).cast(pa.int64()).to_numpy()
    if (
        (ns % 60_000_000_000).any()
        or (np.diff(times) <= 0).any()
        or not np.array_equal(stated, times * 60)
    ):
        raise ValueError("Invalid minute timestamps")
    return times


def clock(root, product, identities):
    data = checked(root / "main" / (product + ".parquet"), identities["main"])
    times = wall(
        pq.read_table(pa.BufferReader(data), columns=["datetime", "datetime_nano"])
    )
    mapping = checked(root / "mapping" / (product + ".csv"), identities["mapping"])
    rows = list(csv.DictReader(io.StringIO(mapping.decode("utf-8-sig"))))
    days = np.asarray([r["date"] for r in rows], dtype="datetime64[D]").astype(int)
    names = np.asarray([r["underlying"] for r in rows])
    regimes = np.cumsum(np.r_[True, names[1:] != names[:-1]])
    return times, days, regimes


def contract_minutes(root, files):
    stamps, values = [], []
    for rec in files:
        raw = checked(root / rec["path"], rec["sha256"])
        table = pq.read_table(
            pa.BufferReader(raw), columns=["datetime", "datetime_nano", *FIELDS]
        )
        if table.num_rows != rec["rows"]:
            raise ValueError("Inventory row count changed")
        stamps.append(wall(table))
        values.append(np.column_stack([table[k].to_numpy() for k in FIELDS]))
    t, v = np.concatenate(stamps), np.concatenate(values)
    ix = np.argsort(t, kind="stable")
    t, v = t[ix], v[ix]
    dup = np.flatnonzero(np.diff(t) == 0)
    if len(dup) and not np.array_equal(v[dup], v[dup + 1], equal_nan=True):
        raise ValueError("Conflicting same-contract duplicate minutes")
    keep = np.r_[True, np.diff(t) > 0]
    return t[keep], v[keep]


def minute_scope(t, raw, reference, days, regimes, product, financial):
    _trade, mapped = trading_calendar(t, days, regimes)
    o, h, low, c, vol, oi0, oi1 = raw.T
    price = (
        np.isfinite(raw[:, :4]).all(1)
        & (low > 0)
        & (low <= np.minimum(o, c))
        & (h >= np.maximum(o, c))
    )
    padded = (vol == 0) & (h == low) & np.isfinite(oi0) & (oi0 == oi1)
    origin, limit = session_spans(t, financial)
    good = price & ~padded & (mapped >= 0) & (origin >= 0)
    kinds, _, linked = boundaries(t, reference, days, financial, good)
    cuts = np.array(
        [MARKET[k] for k in ("train_end", "calibration_end", "development_end")],
        dtype="datetime64[m]",
    ).astype(int)
    split = np.searchsorted(cuts, t, side="right")
    if product in MARKET["held_products"]:
        split = np.where(split == 3, 3, -1)
    linked[0] = False
    linked[1:] &= (mapped[1:] == mapped[:-1]) & (split[1:] == split[:-1])
    segment = np.cumsum(~linked)
    return (
        origin,
        limit,
        split,
        good,
        segment,
        {
            "invalid_price": int((~price).sum()),
            "source_flat": int(padded.sum()),
            "unknown_session_or_map": int(((origin < 0) | (mapped < 0)).sum()),
            "withheld_product_minutes": int((split < 0).sum()),
            "unknown_or_missing_edges": int(np.isin(kinds, [4, 5]).sum()),
            "official_roll_edges": int((mapped[1:] != mapped[:-1]).sum()),
        },
    )


def aggregate(t, v, scope, period):
    origin, limit, split, good, seg, _ = scope
    where = np.flatnonzero(
        good & (split >= 0) & ((t - origin) % period == 0) & (t + period <= limit)
    )
    where = where[where + period <= len(t)]
    end = where + period - 1
    keep = (
        good[end]
        & (t[end] - t[where] == period - 1)
        & (seg[end] == seg[where])
        & (origin[end] == origin[where])
    )
    start, end = where[keep], end[keep]
    if not len(start):
        return
    # Any excluded real trading minute between full bars interrupts the window.
    breaks = (start[1:] != end[:-1] + 1) | (seg[start[1:]] != seg[end[:-1]])
    first = np.r_[0, np.flatnonzero(breaks) + 1]
    return start, end, first, np.diff(np.r_[first, len(start)]), split[start[first]]


def canonical(r):
    try:
        y = float(r["delivery_year"])
        m = float(r["delivery_month"])
    except (ValueError, TypeError, KeyError):
        return None
    if not (1900 <= y <= 2099 and y.is_integer() and 1 <= m <= 12 and m.is_integer()):
        return None
    ex, pr = r["exchange_id"], r["product_id"]
    if not ex or not pr or not r["instrument_id"].startswith(ex + "." + pr):
        return None
    return f"{ex}.{pr}{int(y):04d}{int(m):02d}"


def ticks(path):
    if sha(path) != SOURCE["metadata_sha"]:
        raise ValueError("Wrong static snapshot")
    with path.open(encoding="utf-8-sig", newline="") as fh:
        rows = {}
        for r in csv.DictReader(fh):
            if r["ins_class"] != "FUTURE":
                continue
            k = canonical(r)
            if k is not None:
                rows.setdefault(k, []).append(r)
    info = {}
    for k, data in rows.items():
        if len(data) != 1 or not data[0]["price_tick"]:
            continue
        v = float(data[0]["price_tick"])
        if v > 0 and np.isfinite(v):
            info[k] = v
    return info


def verified(root, cache):
    # Only identities and deterministic bar selection. No fitted operations.
    assert root.resolve() == Path("/Users/bardan/private/tqdata_2015")
    assert pa.__version__ == "26.0.1"
    for rel, h in SOURCE["cache"].items():
        assert sha(cache / rel) == h
    cat = read(cache / "catalog.json")
    assert (
        cat["inputs"] == SOURCE["inputs_hash"] == sha(ROOT / "configs/sources.json.gz")
    )
    assert (
        cat["design"]
        == SOURCE["design_hash"]
        == sha(ROOT / "configs/market-source.json")
    )
    bars = np.memmap(cache / "bars.bin", mode="r", dtype=BAR)
    assert len(bars) == sum(r[-1] for r in cat["runs"])
    lattice = ticks(root / "metadata/futures_symbol_info.csv")
    return cat, bars, lattice


def native(root, cat, bars):
    expected = defaultdict(list)
    for p, c, k, s, j, n in cat["runs"]:
        if s in SPLITS and k in CFG["periods"]:
            expected[p, c, k, s].append((j, n))
    manifest = json.loads(
        gzip.decompress((ROOT / "configs/sources.json.gz").read_bytes())
    )
    grouped = defaultdict(lambda: defaultdict(list))
    for r in manifest["files"]:
        if r["product"] not in MARKET["held_products"]:
            grouped[r["product"]][r["contract"]].append(r)
    assert len(grouped) == 39
    cutoff = np.datetime64(MARKET["development_end"], "m").astype(int)
    for p, contracts in sorted(grouped.items()):
        ref, days, regs = clock(root, p, manifest["clocks"][p])
        for c, files in sorted(contracts.items()):
            t, v = contract_minutes(root, files)
            b = t.searchsorted(cutoff)
            if b == 0:
                continue
            t, v = t[:b], v[:b]
            scope = minute_scope(t, v, ref, days, regs, p, c.startswith("CFFEX."))
            for k in CFG["periods"]:
                out = aggregate(t, v, scope, k)
                if out is None:
                    continue
                start, end, first, lens, splits = out
                assert np.all((splits >= 0) & (splits < len(SPLITS)))
                ids = start[:, None] + np.arange(k)
                x = np.stack(
                    [v[start, 0], v[ids, 1].max(1), v[ids, 2].min(1), v[end, 3]], 1
                )
                f = x * 10000
                assert abs(f - np.rint(f)).max() < 1e-5 and f.max() < 2**52
                tm = t[start]
                for code in np.unique(splits):
                    s = SPLITS[code]
                    same = splits == code
                    wanted = expected.pop((p, c, k, s), [])
                    match = same & (lens >= 512)
                    assert len(wanted) == int(match.sum())
                    for (j, n), a, b in zip(
                        wanted, first[match], lens[match], strict=True
                    ):
                        assert n == b and np.array_equal(
                            tm[a : a + b], bars["time"][j : j + n]
                        )
                        assert np.array_equal(
                            x[a : a + b], bars["value"][j : j + n, :4]
                        )
                    rows = np.repeat(same, lens)
                    yield p, c, k, s, lens[same], x[rows]
        print("Verified", p, flush=True)
    assert not expected


def budget(lengths):
    # Exact count for padded buckets. Do not give padding a price label.
    sizes = np.array(lengths, dtype=np.int64)
    short = sizes[sizes < 512]
    long = sizes[sizes >= 512]
    assert sizes.min() > 0

    def up(a):
        return np.left_shift(1, np.ceil(np.log2(a)).astype(int))

    out = []
    for e in range(CFG["epochs"]):
        phase = e * 64
        # first & last full window compulsory, interior strictly between both
        start = phase or 512
        delta = long - 512
        full = int(
            (
                1
                + (delta > 0).astype(int)
                + np.maximum(0, (delta - start + 511) // 512)
            ).sum()
        )
        early = np.take(CFG["start_lengths"], (np.arange(len(long)) + e) % 8)
        cold = np.r_[early, short]
        padded = int(full * 512 + up(cold).sum())
        valid = int(full * 512 + cold.sum())
        out.append(
            dict(
                full=full,
                cold=len(cold),
                valid=valid,
                padded=padded,
                at_least_16=full + int((cold >= 16).sum()),
                price_targets=4 * valid - full - len(cold),
                first_64_of_full=255 * full,
            )
        )
    return out


def eligibility(root, cache):
    cat, bars, lattice = verified(root, cache)
    parts = defaultdict(list)
    grid = defaultdict(int)
    for p, c, k, s, lens, x in native(root, cat, bars):
        key = f"{s}_{k}"
        parts[key].append(lens)
        tick = lattice.get(c)
        if tick:
            valid = (abs(x / tick - np.rint(x / tick)) < 1e-6).all(1)
            grid[key] += int(valid.sum())
    stats = {}
    for k in CFG["periods"]:
        for s in SPLITS:
            key = f"{s}_{k}"
            lens = np.concatenate(parts[key])
            info = dict(
                native_bars=int(lens.sum()),
                short_runs=int((lens < 512).sum()),
                max_run=int(lens.max()),
            )
            assert info == cat["native"][str(k)][s]
            cut = lens < 512
            stats[key] = dict(
                **info,
                short_bars=int(lens[cut].sum()),
                long_checked=int(lens[~cut].sum()),
                single_bar_runs=int((lens == 1).sum()),
                on_static_grid=grid[key],
                full=int((lens // 512).sum()),
                long_runs=int((~cut).sum()),
            )
    budgets = {k: budget(np.concatenate(parts[f"train_{k}"])) for k in CFG["periods"]}
    per_epoch = []
    for items in zip(*budgets.values(), strict=True):
        row = {key: sum(r[key] for r in items) for key in items[0]}
        row["steps"] = (row["padded"] + CFG["tokens"] - 1) // CFG["tokens"]
        per_epoch.append(row)
    totals = {key: sum(r[key] for r in per_epoch) for key in per_epoch[0]}
    return (
        dict(native=stats, by_period=budgets, epochs=per_epoch, total_per_seed=totals),
        cat,
        bars,
    )
