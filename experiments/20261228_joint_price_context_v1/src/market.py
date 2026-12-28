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


def quota(q, n):
    x = q[:, -n:].reshape(len(q), 16, -1, 4)
    a = x[:, :8, :, 1].max(-1)[:, :, None]
    low = x[:, 8:, :, 2].min(-1)[:, None, :]
    h = x[:, 8:, :, 1].max(-1)[:, None, :]
    yes = ((low < a) & (a < h)).astype(np.int64)
    no = ((low > a) | (a > h)).astype(np.int64)
    f = yes @ no.transpose(0, 2, 1)
    return (f * f.transpose(0, 2, 1)).sum((1, 2)) // 2


def calculate(folder):
    rows, hold = windows(folder)
    tape = np.memmap(folder / "bars.i8", mode="r", dtype="<i8").reshape(-1, 5)
    starts = np.array([i for _, _, i in rows])
    symbols = np.array([p for p, _, _ in rows])
    reserved = np.isin(symbols, hold)
    time = tape[starts + 511, 0]
    date = np.datetime64("2021-01-01", "m").astype(int)
    ensure(time.max() < np.datetime64("2022-10-01", "m").astype(int), "training period")
    splits = dict(
        learn=(~reserved) & (time < date),
        read=(~reserved) & (tape[starts, 0] >= date),
        excluded=reserved,
    )
    ensure(not (splits["learn"] & splits["read"]).any(), "boundary")
    groups = {
        key: support(mask, symbols, time // BLOCK) for key, mask in splits.items()
    }
    tabs = {}
    take = {}
    for n in [64, 128, 512]:
        arrays = []
        for idx in np.array_split(starts, 640):
            q = tape[idx[:, None] + np.arange(512), 1:]
            x = 1e4 * np.log(q / q[:, 0:1, 0:1])
            s = (
                (x[..., 1] - x[..., 2]).sum(1)
                + np.abs(x[:, 1:, 0] - x[:, :-1, 3]).sum(1)
            ) / 512
            y = x[:, -n:] / np.where(s > 0, s, 1.0)[:, None, None]
            arrays.append(targets(y))
        full = np.concatenate(arrays)
        train = full[splits["learn"]]
        avg = train.mean(0)
        zones = []
        for name, j in zip(["distance", "center", "process"], range(3)):
            energy = (train[:, j] - avg[j]) ** 2
            z = energy.sum((1, 2))
            rank = np.argsort(-z)
            relative = (full[splits["excluded"], j] - avg[j]) ** 2
            zones.append(
                dict(
                    name=name,
                    train_rms=float(energy.mean() ** 0.5),
                    held_rms=float(relative.mean() ** 0.5),
                    top1pc_fraction=float(
                        z[rank[: int(np.ceil(len(z) * 0.01))]].sum() / z.sum()
                    ),
                    effective_windows=float(z.sum() ** 2 / (z @ z)),
                )
            )
        tabs[n] = zones
    for n in [96, 192, 384]:
        counts = np.concatenate(
            [
                quota(tape[idx[:, None] + np.arange(512), 1:], n)
                for idx in np.array_split(starts, 80)
            ]
        )
        take[n] = {
            name: support(mask & (counts > 0), symbols, time // BLOCK)
            for name, mask in splits.items()
        }
    return dict(
        windows=len(rows),
        sources=groups,
        reserved=hold,
        crossing=int((~np.logical_or.reduce(list(splits.values()))).sum()),
        cross_questions=take,
        energy=tabs,
    )


if __name__ == "__main__":
    stamp = seal()
    print(
        json.dumps(
            dict(release=stamp, market=calculate(Path(sys.argv[1]))),
            allow_nan=False,
            indent=2,
        )
    )
