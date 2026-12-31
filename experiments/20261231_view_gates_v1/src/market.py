"""Arithmetic only. Compare two exact order-equivalent kernels on training OHLC."""

from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
from frames import parent_runs, forbidden, CUT
from base import ensure, ROOT, sha, save, digest


def angles(q, short):
    log = 1e4 * np.log(q / q[:, :1, :1])
    scale = (
        (log[..., 1] - log[..., 2]).sum(1)
        + np.abs(log[:, 1:, 0] - log[:, :-1, 3]).sum(1)
    ) / q.shape[1]
    # A 16-coordinate counterexample also fits in the original content width.
    z = (
        log[..., 3].reshape(len(q), 16, -1).mean(-1)
        if short
        else log.reshape(len(q), -1)
    )
    n = np.linalg.norm(z, axis=1)
    return z / np.where(n > 0, n, 1)[:, None], scale, n


def kernels(q, k, r, short):
    u = r.integers(k, size=(len(q), 512 // k))
    v = (u + r.integers(1, k, size=u.shape)) % k

    def subsample(i):
        return np.repeat(
            q[np.arange(len(q))[:, None], i + np.arange(0, 512, k)], k, axis=1
        )

    terms = [angles(a, short) for a in (q, subsample(u), subsample(v))]
    if any((t[2] == 0).any() for t in terms):
        return None
    (x, s, _), (y, a, _), (z, b, _) = terms
    within = np.stack([(x * y).sum(1), (x * z).sum(1), (y * z).sum(1)])
    outer = ~np.eye(len(q), dtype=bool)
    cross = (x @ x.T)[outer]
    ratio = np.concatenate([a / s, b / s])
    ensure((ratio > 0).all(), "live price scale")
    # A pure scale fingerprint. It is a separate alternative, not a rank-preserving map.
    t = np.log(s)
    inside = within * np.cos(np.log(np.stack([s / a, s / b, a / b])))
    outside = cross * np.cos((t[:, None] - t[None, :])[outer])

    def cost(pos, neg):
        return float(1 - pos.mean() + np.mean(neg**2))

    return np.array(
        [
            cost(within, cross),
            cost(within**3, cross**3),
            cost(inside, outside),
            np.abs(np.log(ratio)).mean(),
            within.mean(),
            np.mean(cross**2),
        ]
    )


def main(folder, pack, path):
    tape, by, reserved = parent_runs(folder)
    exclude = forbidden(pack)
    groups = defaultdict(list)
    dropped = 0
    for (p, c), index in by.items():
        for start, end in index[1]:
            for i in range(start, end - 511, 512):
                a, b = tape[i, 0], tape[i + 511, 0]
                if a < CUT <= b or (p in reserved and b < CUT):
                    continue
                if any(a < y and b >= x for x, y in exclude[c]):
                    dropped += 1
                    continue
                groups[
                    "extra" if p in reserved else "early" if b < CUT else "later"
                ].append((p, c, i))
    ans = {}
    for panel, rows in sorted(groups.items()):
        idx = np.random.default_rng(72172).permutation(len(rows))
        result = {}
        for k in (2, 4):
            for short in (False, True):
                r = np.random.default_rng(517 + k)
                vals = []
                for chunk in idx[: len(rows) // 24 * 24].reshape(-1, 24):
                    q = np.stack(
                        [tape[rows[i][2] : rows[i][2] + 512, 1:] for i in chunk]
                    ).astype("float64")
                    ensure((q > 0).all(), "price")
                    cost = kernels(q, k, r, short)
                    if cost is not None:
                        vals.append(cost)
                a = np.array(vals)
                result[f"{k}_{'short' if short else 'full'}"] = dict(
                    batches=len(a),
                    omitted=len(rows) - 24 * len(a),
                    cost=a.mean(0).tolist(),
                    better_cube=float((a[:, 1] < a[:, 0]).mean()),
                    better_scale=float((a[:, 2] < a[:, 0]).mean()),
                )
        ans[panel] = dict(
            n=len(rows),
            identity=digest(rows),
            products=len(set(p for p, _, _ in rows)),
            data=result,
        )
    save(
        path,
        dict(
            release=sha(ROOT / "release.json"),
            anonymous=dropped,
            panels=ans,
            columns=[
                "plain",
                "cube",
                "scale_angle",
                "abs_log_scale_shift",
                "same_chart_cos",
                "between_squared_cos",
            ],
        ),
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
