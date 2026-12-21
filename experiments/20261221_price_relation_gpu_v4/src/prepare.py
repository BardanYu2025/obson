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
from .common import FIELDS, MARKET, SPLITS, save_json
from .identity import ROOT, atomic, sha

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


def aggregate(t, v, scope, period, audit=None):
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
    if audit is not None:
        lengths = np.diff(np.r_[first, len(start)])
        regions = split[start[first]]
        for code in np.unique(regions):
            sizes = lengths[regions == code]
            record = audit.setdefault(str(period), {}).setdefault(
                SPLITS[code], {"native_bars": 0, "short_runs": 0, "max_run": 0}
            )
            record["native_bars"] += int(sizes.sum())
            record["short_runs"] += int((sizes < 512).sum())
            record["max_run"] = max(record["max_run"], int(sizes.max()))
    for i, j in zip(first, np.r_[first[1:], len(start)]):
        if j - i < MARKET["window"]:
            continue
        lo, hi = start[i], end[j - 1] + 1
        x = v[lo:hi].reshape(-1, period, 7)
        bars = np.empty(j - i, dtype=BAR)
        bars["time"] = t[start[i:j]]
        y = bars["value"]
        y[:, 0], y[:, 1], y[:, 2], y[:, 3] = (
            x[:, 0, 0],
            x[:, :, 1].max(1),
            x[:, :, 2].min(1),
            x[:, -1, 3],
        )
        qty = x[:, :, 4]
        y[:, 4] = np.where((np.isfinite(qty) & (qty >= 0)).all(1), qty.sum(1), np.nan)
        y[:, 5], y[:, 6] = x[:, 0, 5], x[:, -1, 6]
        y[:, 5:7] = np.where(
            np.isfinite(y[:, 5:7]) & (y[:, 5:7] >= 0), y[:, 5:7], np.nan
        )
        yield int(split[lo]), bars


def prepare(root, out):
    if pa.__version__ != "26.0.1":
        raise ValueError("Pinned pyarrow 26.0.1 required for raw rebuild")
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(
        gzip.decompress((ROOT / "configs/sources.json.gz").read_bytes())
    )
    grouped = defaultdict(lambda: defaultdict(list))
    for record in manifest["files"]:
        grouped[record["product"]][record["contract"]].append(record)
    runs, skipped, native = [], defaultdict(int), {}
    length = 0
    with atomic(out / "bars.bin") as temp:  # noqa: SIM117 - close binary stream before hashing
        with temp.open("wb") as file:
            for product, contracts in sorted(grouped.items()):
                ref, days, regs = clock(root, product, manifest["clocks"][product])
                for contract, files in sorted(contracts.items()):
                    t, v = contract_minutes(root, files)
                    scope = minute_scope(
                        t, v, ref, days, regs, product, contract.startswith("CFFEX.")
                    )
                    for k, value in scope[-1].items():
                        skipped[k] += value
                    for period in MARKET["periods"]:
                        for split, bars in aggregate(t, v, scope, period, native):
                            # Check the quote lattice used for exact rational field identities.
                            price = bars["value"][:, :4] * 10000
                            if (
                                np.max(abs(price - np.rint(price))) > 0.00001
                                or price.max() >= 2**52
                            ):
                                raise ValueError(
                                    f"Unsupported quote precision: {contract}"
                                )
                            runs.append(
                                [
                                    product,
                                    contract,
                                    period,
                                    SPLITS[split],
                                    length,
                                    len(bars),
                                ]
                            )
                            bars.tofile(file)
                            length += len(bars)
                print("Qualified", product, flush=True)
    catalog = {
        "schema": 1,
        "inputs": sha(ROOT / "configs/sources.json.gz"),
        "design": sha(ROOT / "configs/market-source.json"),
        "bars_sha256": sha(out / "bars.bin"),
        "runs": runs,
        "excluded_minutes": dict(skipped),
        "native": native,
    }
    save_json(out / "catalog.json", catalog)
    return catalog
