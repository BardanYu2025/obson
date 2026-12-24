"""Pure array checks. No fitting or torch import in market mode."""

from pathlib import Path
import json
import numpy as np
from .seal import sha, check, save, ROOT


def candidates(x):
    # [batch, 8, 4]. An exchange must move a unique extreme across the other.
    o, h, l, c = x.transpose(2, 0, 1)
    top = h.argmax(1)
    bottom = l.argmin(1)
    good = (
        ((h == h.max(1, keepdims=True)).sum(1) == 1)
        & ((l == l.min(1, keepdims=True)).sum(1) == 1)
        & (top != bottom)
    )

    def move(val, a, b, body):
        far = (np.arange(x.shape[1])[None, :] - b[:, None]) * (a - b)[:, None] < 0
        # Candidate's previous high will replace the maximum at its old position.
        return far & (val >= body[np.arange(len(a)), a, None]) & good[:, None]

    high = move(h, top, bottom, np.maximum(o, c))
    low = move(-l, bottom, top, np.maximum(-o, -c))
    return top, bottom, high, low


def switched(x):
    i, j, a, b = candidates(x)
    a1 = a.any(1)
    idx = np.flatnonzero(a1 | b.any(1))
    q = np.where(a1, 1, 2)[idx]
    left = np.where(a1, i, j)[idx]
    right = np.where(a1, a.argmax(1), b.argmax(1))[idx]
    y = x[idx].copy()
    k = np.arange(len(idx))
    y[k, left, q], y[k, right, q] = x[idx, right, q], x[idx, left, q]
    assert (y[:, :, 1] >= np.maximum(y[:, :, 0], y[:, :, 3])).all()
    assert (y[:, :, 2] <= np.minimum(y[:, :, 0], y[:, :, 3])).all()
    assert np.array_equal(np.sort(y, axis=1), np.sort(x[idx], axis=1))
    assert ((y[:, :, 1].argmax(1) - y[:, :, 2].argmin(1)) * (i[idx] - j[idx]) < 0).all()
    return idx, y


def tabulate(tape, runs, period, n):
    rows = [
        (p, t)
        for p, _, step, part, s, c in runs
        if step == period and part == "train"
        for t in range(s, s + c - 511, 512)
    ]
    syms, starts = zip(*rows)
    assert len(starts) == n and (np.diff(starts) >= 512).all()
    stats = []
    for cut in range(0, n, 256):
        x = tape[np.array(starts[cut : cut + 256])[:, None] + np.arange(512)]
        end = x[:, -1, 0] + period - 1
        assert (np.diff(x[:, :, 0], axis=1) > 0).all() and (
            end < np.datetime64("2022-10-01", "m").astype(int)
        ).all()
        # First and last quarter, disjoint 8-bar clauses. One pair of questions per parent.
        u = np.stack((x[:, :128, 1:], x[:, -128:, 1:]), axis=1).reshape(-1, 8, 4)
        a, b, h, l = candidates(u)
        can = (h | l).any(1).reshape(-1, 2, 16)
        have = can.any(-1).all(-1)
        nat = (a - b).reshape(-1, 2, 16)[:, :, [0]].squeeze(-1)
        usable = (nat != 0).all(-1)
        c = u[:, :, 3]
        approx = (c.argmax(1) - c.argmin(1)).reshape(-1, 2, 16)[:, :, 0]
        stats.append(
            np.column_stack(
                (
                    end,
                    have,
                    usable,
                    np.sign(nat.prod(-1)),
                    np.sign(approx.prod(-1)),
                    can.sum((1, 2)),
                    can[:, 0, 1] & can[:, 1, -2],
                )
            )
        )
    end, eligible, use, y, g, count, fixed = np.concatenate(stats).T
    syms = np.array(syms)
    keep = eligible.astype(bool)
    keys, ct = np.unique(
        (end[keep] - np.datetime64("2016-01-01", "m").astype(int)) // 40320,
        return_counts=True,
    )
    eff = float(ct.sum() ** 2 / (ct @ ct)) if len(ct) else 0.0
    prod, f = np.unique(syms[keep], return_counts=True)
    valid = use.astype(bool)
    bal = [
        float(np.mean((g[t] == z) + 0.5 * (g[t] == 0))) if t.any() else None
        for z in (-1, 1)
        for t in [valid & (y == z)]
    ]
    return dict(
        windows=n,
        fixed=int(fixed.sum()),
        eligible=int(keep.sum()),
        by_product=dict(zip(prod.tolist(), f.tolist())),
        by_time=dict(zip(keys.astype(str).tolist(), ct.tolist())),
        effective=eff,
        raw_valid=int(use.sum()),
        raw_labels=[int((valid & (y == z)).sum()) for z in (-1, 1)],
        close_only_recall=bal,
        eligible_segments=int(count.sum()),
        support=bool(eff >= 16 and len(prod) >= 20 and keep.sum() >= 512),
    )


if __name__ == "__main__":
    import sys

    root = Path(sys.argv[1])
    rev = check()
    for name, f in json.loads((ROOT / "tape.json").read_text()).items():
        assert (root / name).stat().st_size == f["bytes"] and sha(root / name) == f[
            "sha256"
        ]
    bars = np.memmap(root / "bars.i8", dtype="<i8", mode="r").reshape(-1, 5)
    runs = json.loads((root / "runs.json").read_text())
    d = {
        str(p): tabulate(bars, runs, p, n)
        for p, n in [(1, 39681), (5, 6101), (15, 1498)]
    }
    print([(k, r["eligible"], r["effective"], r["support"]) for k, r in d.items()])
    save(Path(sys.argv[2]), dict(revision=rev, periods=d))
