"""Join after retrieval by exchange-contract and minute, validating all four prices."""

from collections import defaultdict
import gzip
import json
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from .checks import ROOT, sha, ensure
from .identity import read
from .data import Panel
from .geometry import bank, itinerary

MARKET = Path("/Users/bardan/private/tqdata_2015")
FIELDS = ("open", "high", "low", "close", "volume", "open_oi", "close_oi")


def prepare(path, review):
    ensure(pa.__version__ == "26.0.1" and np.__version__ == "2.3.3", "dependencies")
    for key, meta in read(ROOT / "configs/tape.json")["files"].items():
        ensure(sha(path / key) == meta["sha256"], key)
    p = Panel(path, {})
    ensure(p.spec == read(ROOT / "configs/windows.json"), "market addresses")
    if review:
        ids, block, snap = itinerary(p)
        ensure(snap == read(ROOT / "configs/gallery.json"), "review roster")
        return p, ids, block

    def clocks(k):
        v = p.rows[k]
        ix = np.asarray([t[2] for t in v])
        return dict(
            calendar=(np.asarray([t[0] for t in v]), p.tape[ix, 0], p.tape[ix + 511, 0])
        )

    ids, block = bank(clocks("write"), clocks("read"))
    return p, ids, block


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


def profiles(a):
    # Signed change within each bar. Never bridge two observation times.
    vol = a[:, :, 0].reshape(-1, 16, 32).sum(-1)
    flow = (a[:, :, 2] - a[:, :, 1]).reshape(-1, 16, 32).sum(-1)
    valid = (vol > 0).all(1)
    v = np.sqrt(vol / np.where(valid, vol.sum(1), 1)[:, None])
    o = np.divide(flow, vol, out=np.zeros_like(flow), where=vol > 0)
    return v, o, valid


def external(panel, rows):
    catalog = json.loads(
        gzip.decompress((ROOT / "configs/sources.json.gz").read_bytes())
    )
    files = defaultdict(list)
    for r in catalog["files"]:
        files[r["product"], r["contract"]].append(r)
    jobs = defaultdict(list)
    for j, (p, c, idx) in enumerate(rows):
        jobs[p, c].append((j, idx))
    v = np.empty((len(rows), 16))
    o = np.empty_like(v)
    valid = np.zeros(len(rows), bool)
    for k, items in jobs.items():
        ensure(k in files, "contract")
        source = load(files[k])
        sel, i = np.array(items).T
        expected = panel.tape[i[:, None] + np.arange(512)]
        raw = align(source, expected.reshape(-1, 5)).reshape(len(items), 512, 3)
        v[sel], o[sel], valid[sel] = profiles(raw)
    return v, o, valid, len(jobs)
