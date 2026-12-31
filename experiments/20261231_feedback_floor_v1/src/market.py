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


# The unit is 1e-9 of one typical bar. All strict inequalities are integer.
UNIT = 10**9
CAP = 8 * UNIT // 10
LEVEL = np.array([-CAP, -UNIT // 5, UNIT // 5, CAP])
CUTS = np.array([-UNIT // 2, 0, UNIT // 2])


def predict(x, feedback):
    out = np.zeros_like(x)
    last = np.zeros(len(x), dtype=np.int64)
    ref = last
    for t, v in enumerate(x.T):
        idx = np.searchsorted(CUTS, v - ref, side="left")
        last = last + LEVEL[idx]
        out[:, t] = last
        ref = last if feedback else v
    return out


def floor(x):
    # Any sequence with per-step amplitude <= CAP must leave at least this much
    # peak-to-trough error, independent of the codebook and of future access.
    k = CAP * np.arange(x.shape[1])
    u, v = x - k, -x - k
    return np.maximum(
        (u - np.minimum.accumulate(u, axis=1)).max(axis=1),
        (v - np.minimum.accumulate(v, axis=1)).max(axis=1),
    )


def coverage(x, rho):
    n = x.shape[1]
    return np.array(
        [
            np.searchsorted(row, row - r, "left").sum()
            for row, r in zip(np.sort(x, axis=1), rho)
        ]
    ) / (n * (n - 1) // 2)


def values(x, hat, bound):
    e = hat - x
    spread = np.ptp(e, axis=1)
    ensure((spread >= bound).all(), "speed inequality")
    a, b = np.diff(x, axis=1), np.diff(hat, axis=1)
    strict = abs(a) > spread[:, None]
    hit = np.sign(a) * np.sign(b) > 0
    ensure((~strict | hit).all(), "adjacent guarantee")
    return dict(
        coverage=coverage(x, spread),
        rho=spread / UNIT,
        near=strict.mean(1),
        adjacent_hits=hit.sum(1),
        nonzero=(a != 0).sum(1),
        mae=np.abs(e).mean(1) / UNIT,
    )


def audit(q):
    a = np.log(q / q[:, 0:1, 0:1]) * 1e4
    scale = (a[:, :, 1] - a[:, :, 2]).mean(1) + abs(a[:, 1:, 0] - a[:, :-1, 3]).sum(
        1
    ) / q.shape[1]
    ensure((scale >= 0).all(), "scale")
    close = a[:, :, 3] / np.maximum(scale[:, None], 1e-12)
    ensure(np.max(abs(close)) < 1e5, "integer range")
    x = np.rint(close * UNIT).astype(np.int64)
    bound = floor(x)
    out = dict(
        floor=bound / UNIT, ceiling=coverage(x, bound), zero=(scale == 0).astype(int)
    )
    for k in (False, True):
        res = values(x, predict(x, k), bound)
        out.update({("closed_" if k else "open_") + key: v for key, v in res.items()})
    return out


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
            rec = dict(
                n=int(mask.sum()),
                zero=int(a["zero"].sum()),
                floor=float(a["floor"].mean()),
                ceiling=float(a["ceiling"].mean()),
            )
            for key in ("closed", "open"):
                rec[key] = {
                    k: float(a[key + "_" + k].mean())
                    for k in ["coverage", "rho", "near", "mae"]
                }
                rec[key]["adjacent"] = float(
                    a[key + "_adjacent_hits"].sum() / max(1, a[key + "_nonzero"].sum())
                )
            rec["wins"] = float((a["closed_coverage"] > a["open_coverage"]).mean())
            rec["losses"] = float((a["closed_coverage"] < a["open_coverage"]).mean())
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
