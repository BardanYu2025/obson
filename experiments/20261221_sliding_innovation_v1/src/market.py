"""No learned weights. Training quotes only, paired at all 520 times."""

import json
import sys
import hashlib
from pathlib import Path
import numpy as np
from .source import get
from .address import parents, W, N
from .grid import codes, restore, move, turns, pack, unpack
from .blocks import bootstrap


def grade(r):
    # side 0 vs 1. Each new item is scored under BOTH backgrounds.
    hist = r[:, :, :-1]
    now = r[:, :, -1]

    def score(x, y):
        return 0.5 + 0.5 * np.sign((x[:, 0] - x[:, 1]) * (y[:, 0] - y[:, 1]))

    def question(x, y):
        near = score(x[:, :, -32:].mean(2), y)
        far = score(x[:, :, -288:-256].mean(2), y)
        return near, far, near - far

    return np.stack([*question(abs(hist), abs(now)), *question(hist, now)], 1)


def observe(p):
    # old at 0, new at 1, plus seven further shifts.
    q, anchor = codes(p[:, :512])
    x = restore(q, anchor)
    t = turns(p[:, :512, 3])
    u = turns(x[:, :, 3], 50)
    e = abs(x / 100 - p[:, :512])
    assert np.all(e <= 0.00500001)
    all8 = np.ones_like(t[:, 7:], bool)
    drift = []
    for j in range(1, 9):
        r, b = codes(p[:, j : j + 512])
        v = restore(r, b)
        neutral, base = move(q, anchor)
        assert np.array_equal(base, b) and np.array_equal(neutral[:, :511], r[:, :511])
        assert np.array_equal(v[:, :-1], x[:, 1:])
        if j <= 7:
            assert np.array_equal(
                turns(p[:, j : j + 512, 3])[:, 7 - j : 510 - j], t[:, 7:]
            )
        if j == 1:
            # track centers 8..510 in windows 0..7 (indices 7..509 of turn array).
            all8 &= u[:, 7:] == t[:, 7:]
            drift = (q[:, 1:] - r[:, :-1] != 0).any(-1).sum(1)
        if j <= 7:
            all8 &= turns(v[:, :, 3], 50)[:, 7 - j : 510 - j] == t[:, 7:]
        q, anchor, x = r, b, v
    # raw returns rather than quantized inputs for the signal check
    rr = np.diff(p[:, 1:513, 3], axis=1, prepend=p[:, 1:2, 0])
    m = grade(rr.reshape(-1, 2, 512))
    stats = np.column_stack(
        [
            e.mean(1),
            e.max((1, 2)),
            (t != 0).sum(1),
            ((t != 0) & (u == t)).sum(1),
            (t == 0).sum(1),
            ((t == 0) & (u != 0)).sum(1),
            (t[:, 7:] != 0).sum(1),
            ((t[:, 7:] != 0) & all8).sum(1),
            drift,
            2816 + 3 * (abs(q) > 1023).sum((1, 2)),
            2816 + 3 * (abs(q) > 767).sum((1, 2)),
        ]
    )
    for z in q[::16]:
        assert np.array_equal(unpack(pack(z)), z)
    return stats, m


def run(dst):
    dst.mkdir(parents=True, exist_ok=False)
    a, runs = get()
    rows = parents(a, runs)
    pr, c, b, i, j, lag = map(np.asarray, zip(*rows))
    idx = np.column_stack((i, j))
    for key in np.unique(pr):
        k = idx[pr == key].ravel()
        x = k[np.argsort(a["m"][k])]
        assert np.all(a["m"][x[1:]] > a["m"][x[:-1] + N - 1])
    out = []
    for s in range(0, len(idx), 128):
        k = idx[s : s + 128, :, None] + np.arange(N)
        assert np.all(np.diff(a["m"][k], axis=1)[:, 0, :] == lag[s : s + 128, None] * W)
        p = 1e4 * np.log(a["x"][k, :4].reshape(-1, N, 4))
        out.append(observe(p))
    v, m = map(np.vstack, zip(*out))
    result = bootstrap(m, b, lambda v: v)
    t = v.sum(0)
    result.update(
        questions=[
            "size",
            "older_size",
            "gain_size",
            "direction",
            "older_direction",
            "gain_direction",
        ],
        products=len(set(pr)),
        contracts=len(set(c)),
        cost_basis="last unlearned lattice, upper bound if every shift <=256",
        mean_bytes=v[:, -2:].mean(0).tolist(),
        max_bytes=v[:, -2:].max(0).tolist(),
        mean_abs=v[:, :4].mean(0).tolist(),
        max_abs=v[:, 4].max(),
        turn_recall=t[6] / t[5],
        false_rate=t[8] / t[7],
        stable=t[10] / t[9],
        max_changed_shared_raw_features=int(v[:, 11].max()),
        counts=t[5:11].tolist(),
        ordering=hashlib.sha256(
            json.dumps(rows, separators=(",", ":")).encode()
        ).hexdigest(),
    )
    np.savez_compressed(
        dst / "evidence.npz",
        prices=v,
        score=m,
        products=pr,
        contracts=c,
        blocks=b,
        idx=idx,
        lag=lag,
    )
    (dst / "market.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(result)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
