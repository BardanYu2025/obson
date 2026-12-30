"""Only prior sealed training runs, same contract and physical minutes."""

from collections import defaultdict
import csv
import numpy as np
from base import ROOT, digest, read, sha, ensure

CUT, LIMIT = [
    int(np.datetime64(value, "m").astype(int)) for value in ("2021-01-01", "2022-10-01")
]


def forbidden(pack):
    for key, expected in read(ROOT / "configs/exclude.json").items():
        ensure(sha(pack / key) == expected, key)
    pool = set(read(pack / "index.json")["pool"])
    ensure(len(pool) == 2000, "anonymous pool")
    by_contract = defaultdict(list)
    with (pack / "windows.csv").open() as fp:
        for r in csv.DictReader(fp):
            if r["id"] in pool:
                n = int(r["minutes"])
                by_contract[r["contract"]].append((int(r["first"]), int(r["last"]) + n))
                pool.remove(r["id"])
    ensure(not pool, "anonymous time intervals")
    return by_contract


def view(x, k):
    v = x.reshape(-1, k, 4)
    return np.stack([v[:, 0, 0], v[:, :, 1].max(1), v[:, :, 2].min(1), v[:, -1, 3]], 1)


def parent_runs(folder):
    for key, item in read(ROOT / "configs/tape.json")["files"].items():
        p = folder / key
        ensure(p.stat().st_size == item["bytes"] and sha(p) == item["sha256"], key)
    tape = np.memmap(folder / "bars.i8", mode="r", dtype="<i8").reshape(-1, 5)
    by = defaultdict(lambda: defaultdict(list))
    addresses = {"read": [], "transfer": []}
    spec = read(ROOT / "configs/rows.json")
    end = 0
    for p, c, n, split, start, count in read(folder / "runs.json"):
        ensure(start == end and count > 0, "tape sequence")
        end = start + count
        if split != "train":
            continue
        ensure(tape[end - 1, 0] + n <= LIMIT, "train")
        by[p, c][n].append((start, end))
        if n == 1:
            for i in range(start, end - 511, 512):
                if p in spec["reserved"]:
                    addresses["transfer"].append((p, c, i))
                elif tape[i, 0] >= CUT:
                    addresses["read"].append((p, c, i))
    ensure(end == len(tape), "length")
    for k, v in addresses.items():
        ensure(dict(n=len(v), addresses=digest(v)) == spec[k], k)
    return tape, by, set(spec["reserved"])


def table(tape, index):
    if not index:
        return np.array([], int), np.empty((0, 5), int), np.array([], int)
    data = np.concatenate([tape[i:j] for i, j in index])
    ensure((np.diff(data[:, 0]) > 0).all(), "duplicate contract time")
    seg = np.repeat(np.arange(len(index)), [j - i for i, j in index])
    return data[:, 0], data, seg


def lookup(t, c, db, k):
    starts, rows, seg = db
    g = t.reshape(-1, k)
    ensure(
        (np.diff(g, axis=1) == 1).all() and (g[:, 0] % k == 0).all(), "partial session"
    )
    expected = g[:, 0]
    i = int(starts.searchsorted(expected[0]))
    j = i + len(expected)
    if j > len(starts) or not np.array_equal(starts[i:j], expected):
        return None
    ensure(np.array_equal(rows[i:j, 1:], view(c, k)), "different price")
    if seg[i] != seg[j - 1]:
        return None
    return rows[i:j, 1:]


def frames(folder, pack, flow):
    exclude = forbidden(pack)
    tape, by, reserved = parent_runs(folder)
    for (p, c), index in by.items():
        r5 = table(tape, index[5])
        r15 = table(tape, index[15])
        for i, j in index[1]:
            for offset in range(i, j - 511, 512):
                parent = tape[offset : offset + 512]
                a, b = int(parent[0, 0]), int(parent[-1, 0])
                if a < CUT <= b or (p in reserved and b < CUT):
                    continue
                key = "extra" if p in reserved else ("early" if b < CUT else "later")
                cnt = flow[key]
                cnt["original"] += 1
                if any(a < y and b >= x for x, y in exclude[c]):
                    cnt["anonymous"] += 1
                    continue
                ensure((np.diff(parent[:, 0]) > 0).all(), "time grid")
                q = np.flatnonzero(parent[:33, 0] % 15 == 0)
                if len(q) == 0:
                    cnt["alignment"] += 1
                    continue
                s = int(q[0])
                frame = parent[s : s + 480]
                t = frame[:, 0]
                bars = frame[:, 1:]
                if not (np.diff(t.reshape(32, 15), axis=1) == 1).all():
                    cnt["gap"] += 1
                    continue
                five = lookup(t, bars, r5, 5)
                fifteen = lookup(t, bars, r15, 15)
                if five is None or fifteen is None:
                    cnt["no_shared_run"] += 1
                    continue
                ensure(
                    (bars > 0).all()
                    and (bars[:, 1] >= np.maximum(bars[:, 0], bars[:, 3])).all()
                    and (bars[:, 2] <= np.minimum(bars[:, 0], bars[:, 3])).all(),
                    "OHLC",
                )
                cnt["shared"] += 1
                yield key, p, c, offset, int(t[-1]), bars, five, fifteen
