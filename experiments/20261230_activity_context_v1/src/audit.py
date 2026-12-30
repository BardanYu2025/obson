"""Locked arithmetic on natural contract peers, never load a price encoder."""

import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys
from collections import defaultdict

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
MARKET = Path("/Users/bardan/private/tqdata_2015")
FIELDS = ("open", "high", "low", "close", "volume", "open_oi", "close_oi")
LENS = (8, 32, 128)
NAMES = ("past", "quarter", "previous", "net", "position", "reverse")
DAY = 1440
BLOCK = 28 * DAY


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def ensure(flag, label):
    if not flag:
        raise ValueError(label)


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


def windows(market, folder):
    ensure(pa.__version__ == "26.0.1" and np.__version__ == "2.3.3", "versions")
    for rel, h in read(ROOT / "release.json")["files"].items():
        ensure(sha(ROOT / rel) == h, rel)
    for rel, meta in read(ROOT / "configs/tape.json")["files"].items():
        ensure(sha(market / rel) == meta["sha256"], rel)
    cc = read(ROOT / "configs/charts.json")["files"]
    for rel in ("index.json", "windows.csv"):
        ensure(sha(folder / rel) == cc[rel], rel)
    pool = set(read(folder / "index.json")["pool"])
    catalog = json.loads(
        gzip.decompress((ROOT / "configs/sources.json.gz").read_bytes())
    )
    lookup = defaultdict(list)
    for r in catalog["files"]:
        lookup[r["product"], r["contract"]].append(r)
    jobs = defaultdict(list)
    counts = defaultdict(int)
    with (folder / "windows.csv").open() as f:
        for r in csv.DictReader(f):
            phase = r["phase"]
            if r["minutes"] != "1" or r["id"] in pool or phase == "cross":
                continue
            jobs[phase, r["product"], r["contract"]].append(int(r["start_row"]))
            counts[phase] += 1
    ensure(counts == dict(early=23012, later=9901), "sample")
    tape = np.memmap(market / "bars.i8", mode="r", dtype="<i8").reshape(-1, 5)
    for (phase, p, c), starts in sorted(jobs.items()):
        ensure((p, c) in lookup, "source missing")
        x = tape[np.array(starts)[:, None] + np.arange(512)]
        ensure(
            np.all(np.diff(x[:, :, 0]) > 0)
            and np.unique(x[:, :, 0]).size == x.shape[0] * 512,
            "unique time",
        )
        v = align(load(lookup[p, c]), x.reshape(-1, 5))[:, 0].reshape(-1, 512)
        yield phase, p, c, x, v


def prefix(v):
    return np.pad(np.cumsum(v, axis=1), ((0, 0), (1, 0)))


def match(keys):
    # Keys are integer and in chronological tie-break order on input.
    if len(keys) < 2:
        return np.empty((2, 0), dtype=int)
    order = np.lexsort(keys.T[::-1])
    q = keys[order]
    change = np.r_[True, np.any(q[:-1] != q[1:], axis=1)]
    ids = np.arange(len(order))
    within = ids - np.maximum.accumulate(np.where(change, ids, 0))
    ends = np.flatnonzero(within % 2 == 1)
    return np.stack((order[ends - 1], order[ends]))


def address(x, k):
    t = x[:, :, 0]
    n, i = np.nonzero(
        (t[:, 193:] // BLOCK) == (t[:, 193 - k - 64 : 512 - k - 64] // BLOCK)
    )
    i = i + 193
    end = t[n, i]
    order = end.argsort()
    n, i, end = n[order], i[order], end[order]
    key = np.column_stack(
        (end // BLOCK, end % DAY, end - t[n, i - k - 1], x[n, i, 1:] - x[n, i - 1, 4:5])
    )
    o, h, lows, c = x[:, :, 1:].transpose(2, 0, 1)
    activity = h - lows + np.abs(o - np.roll(c, 1, axis=1))
    # No queried range ever includes the first bar.
    acc = prefix(activity)
    a = acc[n, i] - acc[n, i - k // 2]
    b = acc[n, i - k // 2] - acc[n, i - k]
    return n, i, end, key, a, b, acc


def features(x, v, k, rows, ends, acc):
    r, t = rows, ends
    close = x[:, :, 4]
    history = close[r[:, None], t[:, None] - k - 1 + np.arange(k + 1)]
    current = close[r, t]
    # Reverse k increments ending at the same previous close.
    prev = history[:, 1:]
    reverse = history[:, 0:1] + history[:, -1:] - history[:, :-1][:, ::-1]
    dist = np.abs(current[:, None] - prev).sum(1)
    alt = np.abs(current[:, None] - reverse).sum(1)
    net = np.abs(prev[:, -1] - history[:, 0])
    full, quarter, last = [acc[r, t] - acc[r, t - j] for j in (k, k // 4, 1)]
    raw = v[r, t]
    total = prefix(v)
    den = total[r, t - k] - total[r, t - k - 64] + 64
    ensure(np.all(den > 0), "volume normalizer")
    return (
        np.stack([full, quarter, last, net, dist, alt], axis=1),
        np.stack([raw, (raw + 1.0) / den], axis=1),
        4 * net <= full,
    )


def pairs(x, v, k):
    n, i, t, key, a, b, acc = address(x, k)
    clocks = x[:, :, 0]
    for level, descriptor in enumerate((key, np.column_stack((key, a, b)))):
        f, g = match(descriptor)
        keep = t[f] < clocks[n[g], i[g] - k - 64]
        f, g = f[keep], g[keep]
        lag = np.arange(k + 2)

        def grid(j):
            return t[j, None] - clocks[n[j, None], i[j, None] - lag]

        ok = np.all(grid(f) == grid(g), axis=1)
        f, g = f[ok], g[ok]
        if not len(f):
            continue
        ensure(
            np.all(t[g] > t[f]) and np.array_equal(descriptor[f], descriptor[g]),
            "pair mismatch",
        )
        ensure(len(np.unique(np.r_[f, g])) == 2 * len(f), "reuse")
        left, y, one = features(x, v, k, n[f], i[f], acc)
        right, z, two = features(x, v, k, n[g], i[g], acc)
        if level:
            ensure(np.array_equal(left[:, 0], right[:, 0]), "unmatched activity")
        points = (
            0.5 + 0.5 * np.sign(y - z)[:, :, None] * np.sign(left - right)[:, None, :]
        )
        yield level, t[f], t[g], points, one & two


def summarize(rows, k, phase, strict):
    if not rows:
        return dict(pairs=0, coverage=False, passed=False)
    blocks, products = defaultdict(list), defaultdict(list)
    for block, p, tally in rows:
        blocks[block].append(tally)
        products[p].append(tally)
    sums = np.stack([np.sum(blocks[b], axis=0) for b in sorted(blocks)])
    counts = sums[:, 0]
    total = sums.sum(0)
    score = total[1:] / total[0]
    ptab = np.array([np.sum(v, axis=0) for v in products.values()])
    peq = (ptab[:, 1:] / ptab[:, 0:1]).mean(0)
    eff = float(total[0] ** 2 / (counts @ counts))
    support = total[0] >= 1000 and len(products) >= 12 and eff >= 16
    rng = np.random.default_rng(19900 + k + int(phase == "later"))
    weights = rng.multinomial(
        len(blocks), np.full(len(blocks), 1 / len(blocks)), size=12000
    )
    draws = weights @ sums
    sim = draws[:, 1:] / draws[:, :1]
    checks = {}
    passed = bool(support)
    for name, idx in (("raw", 0), ("relative", len(NAMES))):
        j = idx + (4 if strict else 0)
        controls = [None, 5, 3, 1, 2] if strict else [None]
        group = {}
        for col in controls:
            if col is None:
                ref, pp, boots = 0.5, 0.5, 0.5
            else:
                ref, pp, boots = score[idx + col], peq[idx + col], sim[:, idx + col]
            lo = float(np.quantile(sim[:, j] - boots, 0.05 / 240))
            delta = float(score[j] - ref)
            balanced = float(peq[j] - pp)
            item = bool(delta >= 0.02 and balanced > 0 and lo > 0)
            passed = passed and item
            group["chance" if col is None else NAMES[col]] = dict(
                diff=delta, low=lo, product_diff=balanced, passed=item
            )
        checks[name] = dict(
            score=dict(zip(NAMES, score[idx : idx + len(NAMES)].tolist())), test=group
        )
    return dict(
        pairs=int(total[0]),
        products=len(products),
        blocks=len(blocks),
        effective=eff,
        coverage=bool(support),
        passed=passed,
        comparisons=checks,
    )


def run(market, folder):
    pool = defaultdict(list)
    addr = hashlib.sha256()
    count = 0
    for phase, p, c, x, v in windows(market, folder):
        count += 1
        for k in LENS:
            for level, f, g, points, low in pairs(x, v, k):
                addr.update(json.dumps([phase, p, c, k, level, len(f)]).encode())
                addr.update(np.column_stack((f, g)).astype("<i8").tobytes())
                for block in np.unique(f // BLOCK):
                    base = f // BLOCK == block
                    for sub, used in (("all", base), ("quiet", base & low)):
                        if used.any():
                            tally = np.r_[used.sum(), points[used].sum(0).ravel()]
                            pool[phase, k, level, sub].append((int(block), p, tally))
    tables = {}
    decision = {}
    for lev, name in enumerate(("activity", "position")):
        decision[name] = []
        for k in LENS:
            ok = True
            for phase in ("early", "later"):
                for sub in ("all", "quiet"):
                    out = summarize(pool[phase, k, lev, sub], k, phase, lev)
                    tables[f"{name}/{k}/{phase}/{sub}"] = out
                    ok = ok and out["passed"]
            if ok:
                decision[name].append(k)
    return dict(
        sha256=sha(ROOT / "release.json"),
        address_digest=addr.hexdigest(),
        contract_phase_jobs=count,
        passed_lengths=decision,
        topic_candidate=128 in decision["position"] and len(decision["position"]) >= 2,
        model_used=False,
        results=tables,
    )


if __name__ == "__main__":
    source, prior, output = map(Path, sys.argv[1:])
    ensure(not output.exists(), "output exists")
    result = run(source, prior)
    with output.open("x") as fp:
        json.dump(result, fp, indent=2, allow_nan=False)
        fp.write("\n")
    print(result["address_digest"], result["passed_lengths"])
