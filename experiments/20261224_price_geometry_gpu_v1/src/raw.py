"""Construct full native-period runs from verified raw minutes, before model work."""

import csv
import gzip
import io
import json
from collections import defaultdict


import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .calendar import boundaries, session_spans, trading_calendar

from .identity import ROOT, read, CFG

FIELDS = ("open", "high", "low", "close", "volume", "open_oi", "close_oi")
MARKET = read(ROOT / "configs/market-source.json")
SPLITS = ("train", "calibration", "development")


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


def native(root):
    if pa.__version__ != "26.0.1":
        raise RuntimeError("raw rebuild requires pyarrow 26.0.1")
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
        print("Checking short and full runs", p, flush=True)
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
                    for a, b in zip(first[same], lens[same], strict=True):
                        yield (
                            p,
                            c,
                            k,
                            s,
                            tm[a : a + b],
                            np.rint(f[a : a + b]).astype("<i8"),
                        )
