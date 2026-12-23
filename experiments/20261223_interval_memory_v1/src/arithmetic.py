"""Real training-region arithmetic on direct prices. No neural imports or learned features."""

import sys
import json
from pathlib import Path
import numpy as np
from .market import panel, REPORT


def unit(x):
    return x / np.maximum(1.0e-12, np.linalg.norm(x, axis=1, keepdims=True))


def intervals(seed, count):
    rng = np.random.default_rng(seed)
    pairs = []
    while len(pairs) < count:
        j = int(rng.integers(1, 10))
        width = int(rng.integers(2 ** (j - 1) + 1, 2**j + 1))
        left = int(rng.integers(0, 513 - width))
        if (left, width) not in pairs:
            pairs.append((left, width))
    return pairs


def wicks(p, pairs):
    a = []
    for i, n in pairs:
        x = p[:, i : i + n]
        top = np.max(x[:, :, 1], axis=1) - np.maximum(x[:, 0, 0], x[:, -1, 3])
        bot = np.minimum(x[:, 0, 0], x[:, -1, 3]) - np.min(x[:, :, 2], axis=1)
        a.extend([top / np.sqrt(n), bot / np.sqrt(n)])
    return np.stack(a, axis=1)


def questions(p):
    c = p[:, :, 3]
    h, l = c.argmax(1), c.argmin(1)
    b = c - (c[:, :1] + np.linspace(0, 1, 512) * (c[:, -1:] - c[:, :1]))
    d = np.diff(c, axis=1)
    return np.stack(
        [
            (h < l) + 0.5 * (h == l),
            ((b[:, 1:-1] > 0) + 0.5 * (b[:, 1:-1] == 0)).mean(1),
            (d[:, 1:] * d[:, :-1] < 0).mean(1),
        ],
        1,
    )


def run(folder):
    prices, t, sym, blocks = panel(folder)
    p = prices[:, 48:560, :].copy()
    p -= p[:, :1, :1].copy()
    answers = questions(p)
    pairs = intervals(391, 1024)
    z = unit(wicks(p, pairs))
    raw = unit(p.reshape(len(p), -1))
    half = unit(p.reshape(len(p), 256, 2, 4).mean(2).reshape(len(p), -1))
    a = unit(np.concatenate([half, unit(z[:, :1024])], axis=1))
    controls = dict(raw=raw, merged=z, same_width_mix=a)
    groups = np.unique(blocks)
    result = []
    for b in groups[16:]:
        # Algebraic price baselines with fixed historical reference windows.
        bank = np.where(blocks < b)[0]
        bank = bank[t[bank, 0].argsort()][-128:]
        q = np.where(blocks == b)[0]
        assert len(bank) == 128 and t[bank, -1].max() < t[q, 0].min()
        y = answers[bank]
        record = dict(block=int(b), queries=len(q), total={})
        for mode, x in controls.items():
            v = x[bank].astype("f8")
            u = v - v.mean(0)
            w = (x[q] - v.mean(0)) @ u.T
            pred = w @ np.linalg.solve(
                u @ u.T + 0.1 * np.eye(len(v)), y - y.mean(0)
            ) + y.mean(0)
            record["total"][mode] = ((pred - answers[q]) ** 2).sum(0).tolist()
        record["total"]["constant"] = ((answers[q] - y.mean(0)) ** 2).sum(0).tolist()
        result.append(record)
    count = sum(r["queries"] for r in result)
    summary = {
        mode: (np.sum([r["total"][mode] for r in result], 0) / count).tolist()
        for mode in result[0]["total"]
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    with (REPORT / "real_arithmetic.json").open("x") as f:
        json.dump(
            dict(blocks=result, queries=count, mse=summary),
            f,
            indent=2,
            allow_nan=False,
        )
        f.write("\n")
    print(count, summary)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("checks disabled")
    run(Path(sys.argv[1]))
