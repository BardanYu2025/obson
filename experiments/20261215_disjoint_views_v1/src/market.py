"""No neural execution. Natural pairs and shortcut arithmetic."""

import json
import hashlib
import sys
from pathlib import Path
from collections import Counter
import numpy as np
from .pool import addresses

C = json.loads(
    (Path(__file__).resolve().parents[1] / "configs/inputs.json").read_text()
)


def choose(x, seed):
    # Randomized, before checking the two transfer labels.
    rng = np.random.default_rng([seed, 151215])
    for length in rng.permutation(C["lengths"]):
        n = int(length)
        hi = np.lib.stride_tricks.sliding_window_view(x[:, 1], n).max(1)
        lo = np.lib.stride_tricks.sliding_window_view(x[:, 2], n).min(1)
        d = {}
        for a in rng.permutation(np.arange(8, 505 - n)).tolist():
            key = (x[a, 0], hi[a], lo[a], x[a + n - 1, 3])
            if hi[a] <= lo[a]:
                continue
            same = d.setdefault(key, [])
            for b in same:
                if abs(a - b) >= n + 8 and not np.array_equal(
                    x[a : a + n], x[b : b + n]
                ):
                    return a, b, n
            same.append(a)
    return None


def scores(t):
    # t is [pair,2,n,4]. Dropped bars are never used to set a view's origin.
    def view(offset):
        v = t.reshape(len(t), 2, -1, 8, 4)[:, :, :, offset : offset + 2].reshape(
            len(t), 2, -1, 4
        )
        y = np.log(v / v[:, :, :1, :1]) * 1e4
        y = y - y.mean((2, 3), keepdims=True)
        return y / np.maximum(1e-8, np.sqrt(np.mean(y * y, (2, 3), keepdims=True)))

    def product(u, v):
        a = u[:, 0] - u[:, 1]
        b = v[:, 0] - v[:, 1]
        return 0.5 + 0.5 * np.sign((a * b).sum((1, 2)).round(9))

    a, b = view(0), view(4)
    return np.stack(
        [
            product(a, b),
            product(np.sort(a, axis=2), np.sort(b, axis=2)),
            product(a, b[:, :, ::-1]),
        ],
        1,
    )


def study(addr, bars):
    records = []
    tables = {}
    for prod, week, off, _, _ in addr:
        x = bars[off : off + 512]["x"][:, :4]
        pair = choose(x, off)
        if pair is None:
            continue
        a, b, n = pair
        t = np.stack([x[a : a + n], x[b : b + n]])
        assert np.array_equal(t[0, [0, -1], [0, 3]], t[1, [0, -1], [0, 3]])
        assert np.ptp(t[:, :, 1].max(1)) == 0 and np.ptp(t[:, :, 2].min(1)) == 0
        hi = t[:, :, 1].argmax(1)
        lo = t[:, :, 2].argmin(1)
        order = np.sign(hi - lo)
        # Duration of the longest consecutive spell strictly above half the range.
        mid = (t[0, :, 1].max() + t[0, :, 2].min()) / 2
        longest = [
            max(np.diff(np.flatnonzero(np.r_[True, row <= mid, True]))) - 1
            for row in t[:, :, 3]
        ]
        rec = (
            prod,
            int(week),
            int(off),
            a,
            b,
            n,
            int(hi[0] - hi[1]),
            int(order[0] * order[1] < 0),
            int(longest[0] - longest[1]),
        )
        records.append(rec)
        tables.setdefault(n, []).append((len(records) - 1, t))
    if not records:
        raise ValueError("No support")
    out = np.empty((len(records), 3))
    for n, pairs in tables.items():
        ix, t = zip(*pairs)
        out[list(ix)] = scores(np.stack(t))
    prod = Counter(v[0] for v in records)

    def detail(ix):
        rows = [records[j] for j in ix]
        if not rows:
            return dict(count=0)
        groups, block = np.unique([v[1] for v in rows], return_inverse=True)
        n = len(groups)
        draws = np.random.default_rng(151215).multinomial(n, [1 / n] * n, size=3000)
        samples = out[ix]
        val = np.column_stack([samples, samples[:, 0] - samples[:, 1]])
        by = np.stack([val[block == i].sum(0) for i in range(n)])
        boot = (draws @ by) / (draws @ np.bincount(block))[:, None]
        return dict(
            count=len(ix),
            products=len(set(z[0] for z in rows)),
            blocks=n,
            arithmetic_order_bag_reverse_gain=val.mean(0).tolist(),
            ci95=np.percentile(boot, [2.5, 97.5], axis=0).tolist(),
        )

    return dict(
        available=len(addr),
        sha=hashlib.sha256(json.dumps(records).encode()).hexdigest(),
        lengths=dict(Counter(z[5] for z in records)),
        most_common=prod.most_common(4),
        all=detail(np.arange(len(records))),
        first_high=detail([i for i, r in enumerate(records) if r[6]]),
        opposite=detail([i for i, r in enumerate(records) if r[7]]),
        duration=detail([i for i, r in enumerate(records) if r[8]]),
    )


def main():
    folder = Path(sys.argv[1])
    for f, h in C["cache"].items():
        with (folder / f).open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == h
    runs = json.loads((folder / "catalog.json").read_text())["runs"]
    bars = np.memmap(
        folder / "bars.bin", mode="r", dtype=[("m", "<i4"), ("x", "<f8", 7)]
    )
    report = {}
    for part in ("train", "development"):
        for period in (1, 5, 15):
            name = part + str(period)
            report[name] = study(addresses(runs, bars, period, part), bars)
            print(name, report[name]["all"], flush=True)
    with Path(sys.argv[2]).open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
