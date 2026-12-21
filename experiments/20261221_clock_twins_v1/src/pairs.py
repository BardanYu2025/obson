"""No learned model. Fixed statistics only on one-minute monthly training paths."""

from pathlib import Path
import hashlib
import json
import sys
from collections import defaultdict
import numpy as np
from .source import get
from .blocks import bootstrap
from .lattice import encode, pack, unpack

W = 7 * 1440
B = 4 * W
N = 512


def exact(times, lag):
    # All 512 row matches must map to a consecutive segment in this run.
    n = len(times)
    j = times.searchsorted(times + lag)
    ok = (j < n) & (times[np.minimum(j, n - 1)] == times + lag)
    failures = np.r_[0, (~ok).cumsum()]
    start = np.flatnonzero(failures[N:] == failures[:-N])
    if not len(start):
        return start, start
    start = start[j[start + N - 1] - j[start] == N - 1]
    return start, j[start]


def parents(a, runs):
    groups = defaultdict(list)
    for pr, c, period, split, start, n in runs:
        if split != "train" or period != 1 or n < 2 * N:
            continue
        assert pr not in ("IF", "OI", "SA", "sn", "lh")
        t = a["m"][start : start + n].astype(np.int64)
        assert (np.diff(t) > 0).all()
        cuts = np.r_[0, 1 + np.flatnonzero(np.diff(t // B)), n]
        for i, j in zip(cuts[:-1], cuts[1:]):
            if j - i >= 2 * N:
                groups[pr, int(t[i] // B)].append((c, start + int(i), t[i:j]))
    rows = []
    for (pr, block), parts in sorted(groups.items()):
        busy = np.zeros(B, dtype=bool)
        for lag in (W, 2 * W, 3 * W):
            choices = []
            for c, start, t in parts:
                first, second = exact(t, lag)
                if len(first):
                    choices.append((int(t[first[0]]), c, start, t, first, second))
            for _, c, start, t, f, s in sorted(choices, key=lambda v: v[:3]):
                pos = 0
                while pos < len(f):
                    left, right = f[pos], s[pos]
                    x, y = t[left : left + N], t[right : right + N]
                    if x[-1] >= y[0]:
                        pos += 1
                        continue
                    if busy[x[0] % B] or busy[y[0] % B]:
                        pos += 1
                        continue
                    k = np.flatnonzero(
                        busy[x[0] % B : x[-1] % B + 1] | busy[y[0] % B : y[-1] % B + 1]
                    )
                    if len(k):
                        pos = int(t[f].searchsorted(x[0] + k[-1] + 1))
                        continue
                    assert np.all(y - x == lag) and x[0] // B == y[-1] // B == block
                    for window in (x, y):
                        busy[window[0] % B : window[-1] % B + 1] = True
                    rows.append(
                        (pr, c, block, int(start + left), int(start + right), lag // W)
                    )
                    pos = int(f.searchsorted(left + N))
    return rows


def normalize(x):
    y = x - x.mean(-1, keepdims=True)
    return y / np.maximum(np.linalg.norm(y, axis=-1, keepdims=True), 1e-12)


def assign(x, y):
    # shape [n,2,k]. Identity beats crossed assignment if the dot product is positive.
    return np.sum((x[:, 0] - x[:, 1]) * (y[:, 0] - y[:, 1]), -1)


def compare(r):
    # Use only within-group returns from each 8-bar unit.
    v = np.sqrt(np.mean(r * r, -1))
    s = r.mean(-1)
    a, b = normalize(v[:, :, ::2]), normalize(v[:, :, 1::2])
    c, d = normalize(s[:, :, ::2]), normalize(s[:, :, 1::2])
    return np.stack(
        [
            assign(a, b),
            assign(np.roll(a, 16, axis=2), b),
            assign(c, d),
            assign(np.roll(c, 16, axis=2), d),
        ],
        1,
    )


def relative(q):
    # A single lossless time basis for a pair of adjacent halves, no extra vector.
    a, b = np.split(q.astype(np.int32).reshape(len(q), 8, 64, 4), 2, axis=2)
    both = a + b
    change = b - a
    assert np.array_equal(
        np.concatenate([(both - change) // 2, (both + change) // 2], axis=2).reshape(
            q.shape
        ),
        q,
    )
    return change.astype(float).mean(2)[:, :, 0]


def observe(a, idx):
    address = idx[:, :, None] + np.arange(N)
    tm = a["m"][address]
    diff = tm[:, 1] - tm[:, 0]
    assert (diff == diff[:, :1]).all() and (diff % W == 0).all()
    clock = normalize((tm % W).astype(float))
    assert (assign(clock, clock) == 0).all()
    p = np.log(a["x"][address, :4].reshape(-1, N, 4)) * 1e4
    q = unpack(pack(encode(p)))
    r = np.diff(p[:, :, 3], axis=1, prepend=p[:, :1, 0])
    r8 = p.reshape(-1, 2, 64, 8, 4)
    u = np.diff(r8[:, :, :, :, 3], axis=-1, prepend=r8[:, :, :, :1, 0])
    raw = compare(u)
    half = r.reshape(len(p), 8, 2, 32)
    change = half[:, :, 1].mean(2) - half[:, :, 0].mean(2)
    # One fixed linear query on signed price codes for a known 64-bar address.
    ans = relative(q)
    check = (0.5 + 0.5 * np.sign(change) * np.sign(ans)).reshape(-1, 16).mean(1)
    sc = 0.5 + 0.5 * np.sign(raw)
    return np.column_stack([sc, sc[:, 0] - sc[:, 1], sc[:, 2] - sc[:, 3], check]), raw


def run(folder):
    folder.mkdir(parents=True, exist_ok=False)
    a, runs = get()
    rows = parents(a, runs)
    pr, c, b, i, j, lag = map(np.asarray, zip(*rows))
    idx = np.column_stack([i, j])
    assert np.unique(idx).size == idx.size
    for key in np.unique(pr):
        loc = idx[pr == key].ravel()
        order = loc[np.argsort(a["m"][loc])]
        assert np.all(a["m"][order[1:]] > a["m"][order[:-1] + 511])
    scored = [
        observe(a, idx[start : start + 256]) for start in range(0, len(rows), 256)
    ]
    scores, margins = map(np.vstack, zip(*scored))
    assert np.isfinite(margins).all()
    out = bootstrap(scores, b, lambda x: x)
    out.update(
        order=[
            "strength",
            "shifted",
            "signed",
            "shifted_signed",
            "strength_gain",
            "signed_gain",
            "addressed_signed",
        ],
        products=len(np.unique(pr)),
        contracts=len(np.unique(c)),
        weekly=np.bincount(lag).tolist(),
        ties=(margins == 0).sum(0).tolist(),
        clock_only=0.5,
        manifest=hashlib.sha256(
            json.dumps(rows, separators=(",", ":")).encode()
        ).hexdigest(),
        product_balanced=np.stack([scores[pr == v].mean(0) for v in np.unique(pr)])
        .mean(0)
        .tolist(),
    )
    np.savez_compressed(
        folder / "pairs.npz",
        scores=scores,
        products=pr,
        contracts=c,
        blocks=b,
        idx=idx,
        lag=lag,
        margins=margins,
    )
    (folder / "counts.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    print(out)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
