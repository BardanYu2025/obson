"""Count addresses for streaming study. Price arithmetic only in training."""

from collections import defaultdict
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
from .relative import relative

ROOT = Path(__file__).resolve().parents[1]
P = dict(days=28)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def timeline(runs, bars, part, length):
    if part not in ("train", "development"):
        raise ValueError(part)
    lookup = defaultdict(list)
    for pr, code, p, split, offset, n in runs:
        if split != part or p != 1 or n < length:
            continue
        if pr in ("lh", "IF", "sn", "OI", "SA"):
            raise ValueError("held product")
        lookup[pr].append(
            (
                int(bars["time"][offset]),
                int(bars["time"][offset + n - 1]),
                code,
                offset,
                n,
            )
        )
    out = []
    for pr in sorted(lookup):
        choices = []
        entries = sorted(lookup[pr])
        for i, (start, end, ca, ia, na) in enumerate(entries):
            for begin, finish, cb, ib, nb in entries[i + 1 :]:
                if begin > end:
                    break
                if ca == cb:
                    continue
                a = bars["time"][ia : ia + na]
                b = bars["time"][ib : ib + nb]
                # A run is continuous in BOTH local clocks, and inside the same 28-day block.
                t, x, y = np.intersect1d(a, b, assume_unique=True, return_indices=True)
                if len(t) < length:
                    continue
                block = t // (P["days"] * 1440)
                cuts = (
                    np.flatnonzero(
                        (np.diff(x) != 1) | (np.diff(y) != 1) | (np.diff(block) != 0)
                    )
                    + 1
                )
                for u, v in zip(np.r_[0, cuts], np.r_[cuts, len(t)], strict=True):
                    for k in range(u, v - length + 1, length):
                        choices.append(
                            (
                                int(t[k + length - 1]),
                                int(t[k]),
                                ca,
                                cb,
                                int(ia + x[k]),
                                int(ib + y[k]),
                                int(block[k]),
                            )
                        )
        last = -1
        for end, start, ca, cb, ia, ib, block in sorted(choices):
            if start <= last:
                continue
            if not np.array_equal(
                bars["time"][ia : ia + length], bars["time"][ib : ib + length]
            ):
                raise ValueError("clock")
            out.append((pr, ca, cb, ia, ib, start, end, block))
            last = end
    return out


def load(path):
    f = ROOT / "release.json"
    for name, h in json.loads(f.read_text())["files"].items():
        if sha(ROOT / name) != h:
            raise ValueError(name)
    s = json.loads((ROOT / "configs/input.json").read_text())
    for name, h in s["cache"].items():
        if sha(path / name) != h:
            raise ValueError(name)
    c = json.loads((path / "catalog.json").read_text())
    if c["inputs"] != s["inputs_hash"] or c["design"] != s["design_hash"]:
        raise ValueError("ids")
    bars = np.memmap(
        path / "bars.bin", mode="r", dtype=[("time", "<i4"), ("quote", "<f8", 7)]
    )
    return bars, c["runs"]


def singles(runs, bars, part, n):
    hits = defaultdict(list)
    for pr, ct, p, split, ix, total in runs:
        if split != part or p != 1:
            continue
        if pr in {"lh", "IF", "sn", "SA", "OI"}:
            raise ValueError("held")
        for j in range(ix, ix + total - n + 1, n):
            a, b = int(bars["time"][j]), int(bars["time"][j + n - 1])
            if a // 40320 == b // 40320:
                hits[pr].append((b, a, j))
    addresses = []
    for pr in sorted(hits):
        last = -1
        for b, a, j in sorted(hits[pr]):
            if a > last:
                addresses.append((pr, j))
                last = b
    return addresses


def stats(runs, bars, part, n):
    rows = timeline(runs, bars, part, n)
    one = singles(runs, bars, part, n)
    prod = defaultdict(set)
    for p, _, _, i, j, a, b, h in rows:
        prod[p].add(h)
    res = dict(
        singles=len(one),
        pairs=len(rows),
        products=len(prod),
        blocks=len({r[-1] for r in rows}),
        eligible=sum(len(prod[r[0]]) >= 8 for r in rows),
        digest=hashlib.sha256(json.dumps([one, rows]).encode()).hexdigest(),
    )
    if n == 513 and part == "train":
        # Log moves of the same 31-bar sections on two distinct observations.
        idx = np.array([r[3:5] for r in rows])
        q = bars["quote"][idx[..., None] + np.arange(1, 513), :4]
        p = relative(q.reshape(-1, 512, 4))
        y = p[..., :2].sum(-1)
        ret = y.cumsum(1)
        truth = 10000 * np.log(q[:, :, :, 3] / q[:, :, :1, 0])
        res["max_error"] = float(abs(ret.reshape(truth.shape) - truth).max())
        if res["max_error"] >= 1e-8:
            raise ArithmeticError()
        # Exact comparisons at quote precision. The first gap of each window is excluded.
        a = np.rint(q[..., 3] * 1.0e4).astype(np.int64)
        dest = np.array([48, 113, 175, 237, 308, 362, 438, 499])
        v = np.sign(a[:, :, dest] - a[:, :, dest - 31])
        valid = v[:, 0] * v[:, 1] != 0
        opp = v[:, 0] * v[:, 1] < 0
        res["direction"] = dict(
            questions=valid.size,
            nonzero=int(valid.sum()),
            opposite=int(opp.sum()),
            windows_with_opposite=int(opp.any(1).sum()),
        )
    return res


if __name__ == "__main__":
    bars, runs = load(Path(sys.argv[1]))
    s = {
        p: {str(k): stats(runs, bars, p, k) for k in (513, 575, 1023)}
        for p in ("train", "development")
    }
    out = ROOT / "runs/market"
    out.mkdir(exist_ok=False, parents=True)
    s["release"] = sha(ROOT / "release.json")
    (out / "results.json").write_text(json.dumps(s, indent=2) + "\n")
    print(s)
