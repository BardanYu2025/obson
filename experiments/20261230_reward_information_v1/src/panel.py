"""Read only prequalified history, validate external outcomes in the same contract."""

import gzip
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
import pyarrow.parquet as pq
from base import ROOT, ensure, read, digest, sha

C = ROOT / "configs"
DAYBLOCK = 28 * 1440
MARKET = Path("/Users/bardan/private/tqdata_2015")
FIELDS = ("open", "high", "low", "close", "volume", "open_oi", "close_oi")


def minute(s):
    return int(np.datetime64(s, "m").astype(int))


def prices(folder):
    for name, stamp in read(C / "tape.json")["files"].items():
        ensure(sha(folder / name) == stamp["sha256"], name)
    t = np.memmap(folder / "bars.i8", mode="r", dtype="<i8").reshape(-1, 5)
    rows = {k: [] for k in ("write", "read", "transfer", "dev")}
    reserved = set(read(C / "protocol.json")["reserved"])
    cut, limit, dev, end = [
        minute(s) for s in ("2021-01-01", "2022-10-01", "2023-01-01", "2025-01-01")
    ]
    for product, contract, period, split, start, n in read(folder / "runs.json"):
        if period != 1 or split == "calibration":
            continue
        for j in range(start, start + n - 511, 512):
            first, last = t[j, 0], t[j + 511, 0]
            if split == "development":
                ensure(dev <= first < last < end, "development")
                name = "dev"
            else:
                ensure(split == "train" and first < last < limit, "market split")
                if product in reserved:
                    name = "transfer"
                elif last < cut:
                    name = "write"
                elif first >= cut:
                    name = "read"
                else:
                    continue
            rows[name].append((product, contract, j))
    spec = read(C / "windows.json")
    for key, v in rows.items():
        ensure(len(v) == spec[key]["n"] and digest(v) == spec[key]["addresses"], key)
    ensure(
        np.diff(sorted(a[2] for v in rows.values() for a in v)).min() >= 512, "overlap"
    )
    return t, rows


def load(records):
    buffers = []
    for rec in records:
        path = MARKET / rec["path"]
        ensure(sha(path) == rec["sha256"], str(path))
        q = pq.read_table(path, columns=["datetime_nano", *FIELDS], use_threads=False)
        ns = q["datetime_nano"].to_numpy()
        ensure(
            len(ns) == rec["rows"] and not np.any(ns % 60_000_000_000),
            "invalid source time",
        )
        buffers.append(
            np.column_stack(
                [ns // 60_000_000_000 + 480, *[q[k].to_numpy() for k in FIELDS]]
            )
        )
    a = np.concatenate(buffers)
    a = a[a[:, 0].argsort(kind="stable")]
    repeat = np.diff(a[:, 0]) == 0
    ensure(
        np.array_equal(a[:-1][repeat], a[1:][repeat], equal_nan=True),
        "conflicting duplicate",
    )
    return a[np.r_[True, ~repeat]]


def align(source, expected):
    i = np.searchsorted(source[:, 0], expected[:, 0])
    ensure(
        (i < len(source)).all() and np.array_equal(source[i, 0], expected[:, 0]),
        "unmatched time",
    )
    bars = source[i, 1:]
    ensure(np.isfinite(bars).all() and (bars[:, 4:] >= 0).all(), "invalid fields")
    ensure(
        np.allclose(bars[:, :4] * 1e4, expected[:, 1:], rtol=0, atol=1e-5),
        "wrong quote",
    )
    ensure(
        not np.any(
            (bars[:, 4] == 0) & (bars[:, 1] == bars[:, 2]) & (bars[:, 5] == bars[:, 6])
        ),
        "filled",
    )
    return bars[:, 4:]


def bank(a, b):
    p, _, end = a["calendar"]
    q, start, now = b["calendar"]
    ensure(end.max() < start.min(), "era")
    blocks, group = np.unique(now // DAYBLOCK, return_inverse=True)
    by_time = np.unique(end // DAYBLOCK, return_inverse=True)[1] % len(blocks)
    pools = [[] for _ in blocks]
    for k in np.unique(end // DAYBLOCK):
        ids = np.flatnonzero(end // DAYBLOCK == k)
        for prod in np.unique(p[ids]):
            j = ids[p[ids] == prod]
            if len(j) >= 8:
                pools[by_time[j[0]]].append((prod, j))
    rng = np.random.default_rng(189)
    ids = []
    for prod, t in zip(q, group, strict=True):
        options = [x for other, x in pools[t] if other != prod]
        if not options:
            raise ValueError("No cross-product gallery")
        ids.append(rng.choice(options[rng.integers(len(options))], 8, replace=False))
    ids = np.stack(ids)
    ensure((np.diff(np.sort(ids, axis=1), axis=1) > 0).all(), "unique")
    ensure((p[ids] != q[:, None]).all() and (p[ids] == p[ids[:, :1]]).all(), "cross")
    ensure(((end[ids] // DAYBLOCK) == (end[ids[:, :1]] // DAYBLOCK)).all(), "time")
    ensure((by_time[ids] == group[:, None]).all(), "blocks")
    return ids, group


def outcomes(tape, rows):
    catalog = json.loads(gzip.decompress((C / "sources.json.gz").read_bytes()))
    files = defaultdict(list)
    for rec in catalog["files"]:
        files[rec["product"], rec["contract"]].append(rec)
    jobs = defaultdict(list)
    for i, (p, c, j) in enumerate(rows):
        jobs[p, c].append((i, j))
    fields = np.empty((len(rows), 512, 3), dtype=np.float64)
    for key, items in jobs.items():
        ensure(key in files, "contract")
        source = load(files[key])
        dest, starts = np.array(items).T
        expected = tape[starts[:, None] + np.arange(512)]
        fields[dest] = align(source, expected.reshape(-1, 5)).reshape(-1, 512, 3)
    return fields, len(jobs)


def groups(tape, src, reserved):
    ensure(
        sha(reserved) == read(C / "reserved.json")["human_reserved_sha"], "human pool"
    )
    omit = {r[2] for group in read(reserved) for pair in group for r in pair}
    gallery = [r for r in src["write"] if r[2] not in omit]
    ensure(len(omit) == 360 and len(gallery) == 23652, "early panel")

    def clocks(items):
        idx = np.array([r[2] for r in items])
        return dict(
            calendar=(np.array([r[0] for r in items]), tape[idx, 0], tape[idx + 511, 0])
        )

    queries = [
        r
        for k in ("read", "transfer")
        for r in src[k]
        if tape[r[2], 0] >= minute("2021-01-01")
    ]
    ensure(len(src["read"]) == 9901 and len(queries) == 12060, "late panel")
    ids, blocks = bank(clocks(gallery), clocks(queries))
    used, compact = np.unique(ids, return_inverse=True)
    rows = [gallery[int(i)] for i in used] + queries
    ensure(not (omit & {x[2] for x in rows}), "reader overlap")
    return rows, compact.reshape(ids.shape), blocks, np.arange(len(queries)) >= 9901
