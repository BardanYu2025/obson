"""Training-era price arithmetic, no weights or fitting."""

import sys
import json
from pathlib import Path
import numpy as np
from checks import seal, ensure, ROOT, sha

BLOCK = 28 * 1440


def windows(folder):
    for key, spec in json.loads((ROOT / "configs/tape.json").read_text())[
        "files"
    ].items():
        f = folder / key
        ensure(f.stat().st_size == spec["bytes"] and sha(f) == spec["sha256"], key)
    rows = [
        (p, contract, i)
        for p, contract, period, split, start, n in json.loads(
            (folder / "runs.json").read_text()
        )
        if period == 1 and split == "train"
        for i in range(start, start + n - 511, 512)
    ]
    products = sorted({t[0] for t in rows})
    ensure(len(rows) == 39681 and len(products) == 39, "scope")
    ensure(
        not set(products).intersection({"lh", "IF", "sn", "OI", "SA"}), "sealed product"
    )
    ensure(all(prev[2] + 512 <= nxt[2] for prev, nxt in zip(rows, rows[1:])), "overlap")
    return rows, products[::5]


def support(mask, product, block):
    _, n = np.unique(block[mask], return_counts=True)
    return dict(
        windows=int(mask.sum()),
        products=len(np.unique(product[mask])),
        blocks=len(n),
        effective=float(n.sum() ** 2 / (n @ n)) if len(n) else 0.0,
    )


def targets(x):
    # Exact all-quote cross distances from the empirical CDF. No price model.
    b, n = x.shape[:2]
    x = x.reshape(b, 16, -1, 4)
    f = x.mean(-1)
    h = f - f.mean(-1, keepdims=True)
    t = h[:, :8] @ h[:, 8:].transpose(0, 2, 1) / h.shape[-1]
    flat = x.reshape(b, -1)
    ids = flat.argsort(1)
    dx = np.diff(np.take_along_axis(flat, ids, 1), axis=1)[:, :, None]
    c = np.eye(16, dtype="i1")[ids[:, :-1] // (n // 4)].cumsum(
        axis=1, dtype=np.int16
    ) / (n // 4)
    a, y = np.split(c, 2, axis=2)
    d = (
        (a * dx).sum(1)[:, :, None]
        + (y * dx).sum(1)[:, None, :]
        - 2 * (a * dx).transpose(0, 2, 1) @ y
    )
    p = d - d.mean(-1, keepdims=True)
    m = p - p.mean(-2, keepdims=True)
    return np.stack([d, m, t], 1)


def blocks(n):
    return (np.arange(512) - (512 - n)) // (n // 16)


def seen(n, spans):
    u = blocks(n)
    counts = np.zeros((8, 8))
    for d in spans:
        q = blocks(d)
        p = np.array([np.mean((q[u == k] >= 0) & (q[u == k] < 8)) for k in range(8)])
        r = np.array([np.mean(q[u == k] >= 8) for k in range(8, 16)])
        counts += p[:, None] * r[None, :]
    # Nested suffixes with ordered halves have disjoint pair support.
    ensure(counts.max() <= 1.0, "double counting")
    return counts


def count(scores):
    return (scores * scores.transpose(0, 2, 1)).sum((1, 2)) // 2


def boards(q, n, c):
    x = q[:, -n:].reshape(len(q), 16, -1, 4)
    a = x[:, :8, :, 1].max(-1)[:, :, None]
    low = x[:, 8:, :, 2].min(-1)[:, None, :]
    high = x[:, 8:, :, 1].max(-1)[:, None, :]
    inside = (low < a) & (a < high)
    outside = (low > a) | (a > high)

    def sub(keep):
        return count(
            (inside * keep).astype(np.int64) @ (outside * keep).transpose(0, 2, 1)
        )

    return np.column_stack([sub(True), sub(c > 0), sub(c >= 1 - 1e-12), sub(c == 0)])


def collide(n):
    # Swap two historical ranges and two recent one-sided ranges independently.
    start = 512 - n
    width = n // 16
    mid = start + n // 2
    left = start + width
    right = mid + width
    x = np.zeros((4, 512, 4))
    x[:, mid:] = 6
    for k in range(4):
        a, b = (4, 8) if k < 2 else (8, 4)
        x[k, left - 1, 1:3] = a, -a
        x[k, left, 1:3] = b, -b
        one, two = ((6, 3), (9, 6)) if k % 2 == 0 else ((9, 6), (6, 3))
        x[k, right - 1, 1:3] = one
        x[k, right, 1:3] = two
    s = (
        (x[:, :, 1] - x[:, :, 2]).sum(1) + np.abs(x[:, 1:, 0] - x[:, :-1, 3]).sum(1)
    ) / 512
    ensure(np.ptp(s) == 0 and s[0] > 0, "scale")
    a = x[:, left - 1 : left + 1, 1, None]
    lo = x[:, None, right - 1 : right + 1, 2]
    hi = x[:, None, right - 1 : right + 1, 1]
    answer = ((a > lo) & (a < hi)).astype(int)
    ensure(
        (answer[0] == answer[3]).all()
        and (answer[1] == answer[2]).all()
        and (answer[0] + answer[1] == 1).all(),
        "switch",
    )
    old = []
    for w in (64, 128, 512):
        old.append(targets(x[:, -w:] / s[:, None, None]))
    z = np.stack(old, axis=1)
    err = float(np.ptp(z, axis=0).max())
    ensure(err < 1e-9 and not np.any(x[0] - x[1] - x[2] + x[3]), "unseen")

    def delta(u):
        return (u[0] - u[1] - u[2] + u[3]) / 4

    follow = targets(x[:, -n:] / s[:, None, None])
    return dict(
        positions_1=[left, left + 1, right, right + 1],
        answers=answer.tolist(),
        old_max_error=err,
        aligned_interaction=float(np.abs(delta(follow)).max()),
        aligned_range=float(np.ptp(follow, axis=0).max()),
    )


def market(folder):
    rows, hold = windows(folder)
    tape = np.memmap(folder / "bars.i8", mode="r", dtype="<i8").reshape(-1, 5)
    starts = np.asarray([j for p, c, j in rows])
    live = np.asarray([p in hold for p, c, j in rows])
    times = tape[starts + 511, 0]
    ensure(times.max() < np.datetime64("2022-10-01", "m").astype(int), "train")
    out = {}
    for n in (96, 192, 384):
        c = seen(n, (64, 128, 512))
        v = np.concatenate(
            [
                boards(tape[idx[:, None] + np.arange(512), 1:], n, c)
                for idx in np.array_split(starts, 80)
            ]
        )

        def stats(mask):
            keep = v[mask & (v[:, 0] > 0)]
            return dict(
                windows=len(keep),
                boards=int(keep[:, 0].sum()),
                all_four_any=float((keep[:, 1] / keep[:, 0]).mean()),
                all_four_full=float((keep[:, 2] / keep[:, 0]).mean()),
                none=float((keep[:, 3] / keep[:, 0]).mean()),
            )

        out[n] = dict(
            fraction=float(c.mean()),
            uncovered=int((c == 0).sum()),
            full=int((c >= 1 - 1e-12).sum()),
            partial=int(((c > 0) & (c < 1 - 1e-12)).sum()),
            cells=c.tolist(),
            all=stats(np.ones_like(live)),
            reserved=stats(live),
            collision=collide(n),
        )
    return out


if __name__ == "__main__":
    stamp = seal()
    print(
        json.dumps(
            dict(release=stamp, market=market(Path(sys.argv[1]))),
            allow_nan=False,
            indent=2,
        )
    )
