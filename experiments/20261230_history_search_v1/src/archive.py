"""Previously sealed addresses and aggregate pairwise scores."""


import numpy as np
from base import ROOT, ensure, digest, read, sha

C = ROOT / "configs"
BLOCK = 28 * 1440
WIDTHS = (8, 32, 128)


def minute(s):
    return int(np.datetime64(s, "m").astype(int))


def load(folder):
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


def load_scores(path, archive):
    s = read(C / "scores.json")
    ensure(
        sha(archive) == s["archive"]["sha256"]
        and sha(path / "score-seal.json") == s["seal"],
        "archive",
    )

    def read_arrays(f, h, names):
        ensure(sha(f) == h["sha256"], "sealed scores")
        with np.load(f, allow_pickle=False) as z:
            return [z[k] for k in names]

    ids, groups, price, centered, linear = read_arrays(
        path / "controls.npz",
        s["controls"],
        ["ids", "group", "price", "centered", "linear"],
    )
    scores = {}
    for arm, entry in s["scores"].items():
        row, trained, initial = read_arrays(
            path / arm / "all-scores.npz", entry, ["row", "sim_trained", "sim_initial"]
        )
        ensure(np.array_equal(row, np.arange(len(ids))), "query order")
        scores[arm] = trained
        scores[arm + " init"] = initial
    scores.update(OHLC=price, centered=centered, multiscale=linear)
    for x in scores.values():
        ensure(x.shape == ids.shape and np.isfinite(x).all(), "nonfinite")
    return ids, groups, scores


def index(rows, tape, ids, groups):
    lib, query = rows["write"], rows["dev"]
    source = np.array([r[2] for r in lib], dtype="<i8")[ids]
    q = np.asarray([r[2] for r in query], dtype="<i8")
    cat = read(C / "gallery.json")
    import hashlib

    for a, k in ((q, "query_offsets"), (source, "candidate_offsets")):
        ensure(hashlib.sha256(a.tobytes()).hexdigest() == cat[k], k)
    ensure((tape[source + 511, 0] < tape[q, 0][:, None]).all(), "time")
    p = np.array([r[0] for r in lib])[ids]
    ensure(
        (p == p[:, :1]).all() and (p != np.array([r[0] for r in query])[:, None]).all(),
        "products",
    )
    labels = np.unique(tape[q + 511, 0] // BLOCK, return_inverse=True)[1]
    ensure(np.array_equal(labels, groups), "block")
    return q
