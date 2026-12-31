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


def grid(x, limit):
    # Maintain a single open piece per window, independently for each budget.
    n = len(x)
    low = high = x[:, 0, None, :]
    count = np.ones((n, len(limit)), dtype=int)
    for i in range(1, x.shape[1]):
        v = x[:, i, None, :]
        a, b = np.minimum(low, v), np.maximum(high, v)
        cut = (b - a > limit[None, :, None]).any(axis=2)
        low = np.where(cut[:, :, None], v, a)
        high = np.where(cut[:, :, None], v, b)
        count += cut
    return count


def describe(q):
    x = np.log(q / q[0, 0]) * 1e4
    scale = (x[:, 1] - x[:, 2]).mean() + np.abs(x[1:, 0] - x[:-1, 3]).sum() / len(x)
    return x / (scale if scale > 0 else 1.0), complexity(q)


def survey(rows):
    limits = np.array([1.0, 2.0, 4.0])
    repeated = np.array([t for _, t in rows])
    ret = {}
    for name, ch in [("close", slice(3, 4)), ("ohlc", slice(0, 4))]:
        buckets = []
        for i in range(0, len(rows), 1024):
            x = np.stack([q[:, ch] for q, _ in rows[i : i + 1024]])
            counts = grid(x, limits)
            # Unrestricted oracle for 64 equal-time chunks of 8. Same value count, free fixed addresses.
            fixed = np.ptp(x.reshape(len(x), 64, 8, -1), axis=2).max((1, 2))
            buckets.append((counts, fixed))
        counts, fixed = [np.concatenate(v) for v in zip(*buckets)]
        ensure((counts[:, 1:] <= counts[:, :-1]).all(), "nested")
        for group, take in [("all", np.ones(len(rows), bool)), ("repeated", repeated)]:
            if not take.any():
                continue
            r = {}
            for i, limit in enumerate(limits):
                c = counts[take, i]
                equal = fixed[take] <= limit
                ensure((c[equal] <= 64).all(), "fixed covered")
                r[int(limit)] = dict(
                    n=len(c),
                    median=float(np.median(c)),
                    p95=int(np.quantile(c, 0.95, method="higher")),
                    fit64=float(np.mean(c <= 64)),
                    fixed64=float(equal.mean()),
                )
            ret.setdefault(name, {})[group] = r
    return ret


def main(folder, pack, dest):
    tape, by, reserved = parent_runs(folder)
    exclude = forbidden(pack)
    out = {}
    for (p, c), idx in by.items():
        for i, j in idx[1]:
            for k in range(i, j - 511, 512):
                a, b = tape[k, 0], tape[k + 511, 0]
                if (
                    a < CUT <= b
                    or (p in reserved and b < CUT)
                    or any(a < y and b >= x for x, y in exclude[c])
                ):
                    continue
                panel = (
                    "early" if b < CUT else ("products" if p in reserved else "later")
                )
                t, q = tape[k : k + 512, 0], tape[k : k + 512, 1:]
                ensure(
                    np.all(np.diff(t) > 0) and q.min() > 0,
                    "minutes and positive quotes",
                )
                out.setdefault(panel, []).append(describe(q))
    save(
        dest,
        dict(
            release=sha(ROOT / "release.json"),
            panels={name: survey(rows) for name, rows in out.items()},
        ),
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
