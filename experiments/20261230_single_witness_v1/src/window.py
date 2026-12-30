"""Verified 211 training region with the January-March 2021 reference bank."""

from types import SimpleNamespace
import numpy as np
from base import ROOT, digest, ensure, read, sha

START, CUT, LIMIT = (
    int(np.datetime64(x, "m").astype(int))
    for x in ("2021-01-01", "2021-04-01", "2022-10-01")
)


def windows(folder):
    for key, t in read(ROOT / "configs/tape.json")["files"].items():
        f = folder / key
        ensure(f.stat().st_size == t["bytes"] and sha(f) == t["sha256"], key)
    spec = read(ROOT / "configs/rows.json")
    tape = np.memmap(folder / "bars.i8", mode="r", dtype="<i8").reshape(-1, 5)
    rows = {"read": [], "transfer": []}
    for p, c, f, s, k, n in read(folder / "runs.json"):
        if s != "train" or f != 1:
            continue
        for j in range(k, k + n - 511, 512):
            ensure(tape[j + 511, 0] < LIMIT, "train split")
            if p in spec["reserved"]:
                rows["transfer"].append((p, c, j))
            elif tape[j, 0] >= START:
                rows["read"].append((p, c, j))
    for k, r in rows.items():
        ensure(dict(n=len(r), addresses=digest(r)) == spec[k], k)
    lib = [r for r in rows["read"] if tape[r[2] + 511, 0] < CUT]
    train = [r for r in rows["read"] if tape[r[2], 0] >= CUT]
    extra = [r for r in rows["transfer"] if tape[r[2], 0] >= CUT]
    allrows = lib + train + extra
    p, c, t = zip(*allrows, strict=True)
    t = np.asarray(t)
    ensure((np.diff(np.sort(t)) >= 512).all(), "offset overlap")
    ids = t[:, None] + np.arange(512)
    tm = tape[ids, 0]
    ensure((np.diff(tm, axis=1) > 0).all(), "time")
    for contract in set(c):
        series = tm[np.asarray(c) == contract]
        ensure(len(np.unique(series)) == series.size, "repeated contract bar")
    ensure(tm[: len(lib), -1].max() < tm[len(lib) :, 0].min(), "cut")
    a = tape[ids, 1:]
    ensure((a > 0).all(), "quotes")
    return SimpleNamespace(
        a=a,
        p=np.asarray(p),
        start=tm[:, 0],
        end=tm[:, -1],
        m=len(lib),
        n=len(train),
        identity=digest(allrows),
        dropped=len(rows["read"]) - len(train) - len(lib),
    )
