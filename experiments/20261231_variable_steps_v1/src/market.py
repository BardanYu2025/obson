"""Training panel arithmetic. No torch imports or real weights."""

from pathlib import Path
import sys
import numpy as np
from base import ensure, save, ROOT, sha
from frames import CUT, parent_runs, forbidden


def complexity(x):
    hi = x[:, 1].max()
    lo = x[:, 2].min()
    s = np.sign(2 * x[:, 3] - hi - lo)
    s = s[s != 0]
    return bool(4 * abs(x[-1, 3] - x[0, 0]) <= hi - lo and (s[1:] != s[:-1]).sum() >= 4)


from math import comb
from functools import lru_cache

UNIT = 10**9
BIN = 2 * UNIT
G = 16


@lru_cache(None)
def count(n, k):
    return sum(2**j * comb(n, j) * comb(k, j) for j in range(min(n, k) + 1))


def bits(n):
    return 4 + (count(n, n * 9 // 16) - 1).bit_length()


def rank(vector, k):
    # Prefix order 0, -1, +1, -2, +2, ...
    index = 0
    for m, v in enumerate(vector):
        v = int(v)
        ensure(abs(v) <= k, "l1")
        n = len(vector) - m - 1
        if v:
            index += count(n, k)
            for step in range(1, abs(v)):
                index += 2 * count(n, k - step)
            if v > 0:
                index += count(n, k - v)
        k -= abs(v)
    return index


def unrank(index, n, k):
    ensure(0 <= index < count(n, k), "index")
    out = []
    for m in range(n - 1, -1, -1):
        if index < count(m, k):
            out.append(0)
            continue
        index -= count(m, k)
        for v in range(1, k + 1):
            c = count(m, k - v)
            if index < 2 * c:
                out.append(v if index >= c else -v)
                index %= c
                k -= v
                break
            index -= 2 * c
    ensure(len(out) == n and index == 0, "inverse")
    return np.asarray(out)


def pack(x):
    n = len(x)
    ensure(n in (32, 512) and bits(n) <= n * 2, "budget")
    q, h = choose(x[None, :])
    idx = rank(np.diff(q[0], prepend=0), n * 9 // 16)
    return (16 * idx + int(h[0])).to_bytes(n // 4, "big")


def unpack(data):
    n = len(data) * 4
    ensure(n in (32, 512), "length")
    idx, h = divmod(int.from_bytes(data, "big"), 16)
    q = np.cumsum(unrank(idx, n, n * 9 // 16))
    return BIN * q + UNIT - h * (BIN // G)


def choose(x):
    # Point to the first offset attaining minimum sum of absolute steps.
    best = np.full(len(x), np.iinfo(np.int64).max)
    h = np.zeros(len(x), dtype=np.int64)
    for i in range(G):
        q = (x + i * (BIN // G)) // BIN
        cost = abs(np.diff(q, axis=1, prepend=0)).sum(1)
        use = cost < best
        h[use] = i
        best[use] = cost[use]
    ensure((best <= x.shape[1] * 9 // 16).all(), "variation budget")
    return (x + h[:, None] * (BIN // G)) // BIN, h


def audit(q):
    a = np.log(q / q[:, 0:1, 0:1]) * 1e4
    n = q.shape[1]
    scale = (a[:, :, 1] - a[:, :, 2]).mean(1) + abs(a[:, 1:, 0] - a[:, :-1, 3]).sum(
        1
    ) / n
    close = a[:, :, 3] / np.maximum(scale[:, None], 1e-12)
    ensure(np.max(abs(close)) < 1e5, "integer range")
    x = np.rint(close * UNIT).astype(np.int64)
    ensure(
        np.all(abs(np.diff(x, axis=1, prepend=0)).sum(1) <= n * (UNIT + 1)),
        "price bound",
    )
    cells, phase = choose(x)
    hat = cells * BIN + UNIT - phase[:, None] * (BIN // G)
    e = hat - x
    err = np.ptp(e, axis=1)
    ensure(np.all(abs(e) <= UNIT) and (err < BIN).all(), "bin")
    rows = np.sort(x, axis=1)
    pairs = n * (n - 1) // 2
    cov = (
        np.array(
            [np.searchsorted(row, row - r, "left").sum() for row, r in zip(rows, err)]
        )
        / pairs
    )
    hard = (
        np.array([np.searchsorted(row, row - BIN, "right").sum() for row in rows])
        / pairs
    )
    ties = np.array(
        [
            sum(v * (v - 1) // 2 for v in np.unique(z, return_counts=True)[1])
            for z in cells
        ]
    )
    ensure((hard <= cov).all() and (cov <= 1 - ties / pairs + 1e-12).all(), "coverage")
    steps = abs(np.diff(cells, axis=1, prepend=0)).sum(1)
    return dict(
        coverage=cov,
        guaranteed=hard,
        separated=1 - ties / pairs,
        mae=abs(e).mean(1) / UNIT,
        rho=err / UNIT,
        steps=steps,
        adjacent=(np.diff(cells, axis=1) != 0).sum(1),
        moved=(np.diff(x, axis=1) != 0).sum(1),
    )


def describe(rows):
    q = np.stack([v[0] for v in rows])
    f = np.asarray([v[1] for v in rows])
    report = {}
    for n in [32, 512]:
        parts = [audit(q[i : i + 512, :n]) for i in range(0, len(q), 512)]
        raw = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
        report[n] = {}
        for label, mask in [("all", np.ones(len(q), bool)), ("repeated", f)]:
            if not mask.any():
                continue
            a = {k: v[mask] for k, v in raw.items()}
            rec = {
                k: float(v.mean())
                for k, v in a.items()
                if k not in ("adjacent", "moved")
            }
            rec.update(
                n=int(mask.sum()),
                max_steps=int(a["steps"].max()),
                bits=bits(n),
                adjacent_hit_nonflat=float(
                    a["adjacent"].sum() / max(1, a["moved"].sum())
                ),
            )
            report[n][label] = rec
    return report


def main(folder, pack, dest):
    tape, by, reserved = parent_runs(folder)
    exclude = forbidden(pack)
    out = {}
    for (p, c), idx in by.items():
        for n in (1, 5, 15):
            for i, j in idx[n]:
                for k in range(i, j - 511, 512):
                    a, b = tape[k, 0], tape[k + 511, 0] + n - 1
                    if (
                        a < CUT <= b
                        or (p in reserved and b < CUT)
                        or any(a < y and b >= x for x, y in exclude[c])
                    ):
                        continue
                    panel = (
                        "early"
                        if b < CUT
                        else ("products" if p in reserved else "later")
                    )
                    t, q = tape[k : k + 512, 0], tape[k : k + 512, 1:]
                    ensure(
                        np.all(np.diff(t) >= n) and q.min() > 0,
                        "minutes and positive quotes",
                    )
                    out.setdefault(f"{n}-{panel}", []).append((q, complexity(q)))
    ensure(
        sum(len(out["1-" + p]) for p in ("early", "products", "later")) == 27681,
        "panel",
    )
    save(
        dest,
        dict(
            release=sha(ROOT / "release.json"),
            panels={name: describe(rows) for name, rows in sorted(out.items())},
        ),
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
