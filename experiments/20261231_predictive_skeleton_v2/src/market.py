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


def describe(q, k):
    a = np.log(q / q[0, 0]) * 1e4
    s = (a[:, 1] - a[:, 2]).mean() + np.abs(a[1:, 0] - a[:-1, 3]).sum() / len(q)
    mid = a.mean(1) / max(s, 1.0e-12)
    metrics = []
    for w in (16, 64, 128):
        start = 1 + k % (511 - w)
        y = mid[start : start + w]
        l, r = mid[start - 1], mid[start + w]
        pred = l + (r - l) * np.arange(1, w + 1) / (w + 1)
        lin = np.linspace(mid[0], mid[-1], 512)[start : start + w]
        metrics.append([y @ y, (y - lin) @ (y - lin), (y - pred) @ (y - pred)])
    return mid, complexity(q), metrics


def survey(rows):
    m = np.stack([v[0] for v in rows])
    f = np.array([v[1] for v in rows])
    info = np.array([v[2] for v in rows])
    t = np.stack([np.ones(512), np.arange(512)], 1)
    result = {}
    for name, idx in [("all", np.ones(len(m), bool)), ("repeated", f)]:
        if idx.sum() == 0:
            continue
        a = m[idx]
        b = a - (a @ t) @ np.linalg.pinv(t)

        def summary(x):
            vals = np.linalg.eigvalsh(x.T @ x)[::-1]
            return {k: float(vals[:k].sum() / vals.sum()) for k in [1, 4, 16, 64]}

        errors = info[idx].sum(0)
        result[name] = dict(
            n=len(a),
            raw=summary(a),
            detrended=summary(b),
            line={
                k: dict(raw_r2=float(1 - e / v), against_chord=float(1 - e / w))
                for k, (v, w, e) in zip((16, 64, 128), errors)
            },
        )
    return result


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
                out.setdefault(panel, []).append(describe(q, k))
    save(
        dest,
        dict(
            release=sha(ROOT / "release.json"),
            panels={name: survey(rows) for name, rows in out.items()},
        ),
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
