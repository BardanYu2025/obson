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
