"""Natural training history. Arithmetic only, no learned weights or real activations."""

from pathlib import Path
import sys
import numpy as np
from base import sha, save, ensure, ROOT
from frames import parent_runs, forbidden, CUT


def repeated(x):
    high = x[:, :, 1].max(1)
    low = x[:, :, 2].min(1)
    s = np.sign(2 * x[:, :, 3] - high[:, None] - low[:, None])
    return (4 * abs(x[:, -1, 3] - x[:, 0, 0]) <= high - low) & np.asarray(
        [np.count_nonzero(np.diff(row[row != 0])) >= 4 for row in s]
    )


def marks(q):
    # Ties require *all* highs before *all* lows, or all after.
    m = q[..., 1] == q[..., 1].max(-1, keepdims=True)
    v = q[..., 2] == q[..., 2].min(-1, keepdims=True)
    n = q.shape[-2]
    return ((n - 1 - m[..., ::-1].argmax(-1)) < v.argmax(-1)).astype(int) - (
        (n - 1 - v[..., ::-1].argmax(-1)) < m.argmax(-1)
    )


def prediction(a):
    u = a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-15)
    i, j = np.triu_indices(4, 1)
    scores = (u[:, i] * u[:, j]).sum(-1)
    return scores[:, :3] + scores[:, 3:][:, ::-1]


# Permutations of blocks of integer candle motions. Keep gaps at original slots.
def permute(p, tm, k, rng):
    b, n, _ = p.shape
    ensure(n % k == 0, "block")
    gap = np.zeros((b, n), np.int64)
    gap[:, 1:] = p[:, 1:, 0] - p[:, :-1, 3]
    cut = np.ones((b, n), bool)
    cut[:, 1:] = (np.diff(tm, axis=1) != 1) | (gap[:, 1:] != 0)
    # Only move intact length-k blocks within the same uninterrupted run.
    group = cut.cumsum(1).reshape(b, -1, k)
    source = group[:, :, 0]
    mobile = source == group[:, :, -1]
    origin = np.arange(n // k)[None, :]
    key = np.where(mobile, source, 2 * n + origin)
    candidates = np.argsort(key + rng.random(key.shape), axis=1)
    destinations = np.argsort(key, axis=1, kind="stable")
    order = np.empty_like(candidates)
    np.put_along_axis(order, destinations, candidates, axis=1)
    idx = (order[:, :, None] * k + np.arange(k)).reshape(b, n)
    offsets = p - p[:, :, :1]
    u = np.take_along_axis(offsets, idx[:, :, None], axis=1)
    close = p[:, 0, 0, None] + (gap + u[:, :, 3]).cumsum(1)
    result = u + (close - u[:, :, 3])[:, :, None]
    ensure(
        np.array_equal(p[:, 0, 0], result[:, 0, 0])
        and np.array_equal(p[:, -1, 3], result[:, -1, 3]),
        "endpoint",
    )
    ensure(np.array_equal(result[:, 1:, 0] - result[:, :-1, 3], gap[:, 1:]), "gap")
    ensure(np.array_equal(p[:, :, 0][cut], result[:, :, 0][cut]), "jump location")
    return result, idx


def changed(p, tm, k, s, rng):
    v = p.copy()
    moved = np.zeros(len(p))
    pending = np.arange(len(p))
    for _ in range(12):
        if not len(pending):
            break
        part, idx = permute(p[pending], tm[pending], k, rng)
        ok = (marks(part) == s[pending]) & (part.min(axis=(1, 2)) > 0)
        v[pending[ok]] = part[ok]
        moved[pending[ok]] = (idx[ok] != np.arange(idx.shape[1])).mean(1)
        pending = pending[~ok]
    missed = np.zeros(len(p))
    missed[pending] = 1.0
    ensure((marks(v) == s).all(), "same answers")
    return v, moved, missed


def score(p, y):
    mid = np.log(p[..., 1:3]).mean(-1)
    out = prediction(mid - mid.mean(-1, keepdims=True))
    ok = out >= out.max(-1, keepdims=True) - 1.0e-10
    return (ok * y).sum(1) / ok.sum(1)


def batch(rows, k, rng):
    q = np.stack([t[0] for t in rows])
    dates = q[:, -1, 0] // (28 * 1440)
    p = q[:, :, 1:].reshape(-1, 4, 128, 4)
    s = marks(p)
    keep = (s != 0).all(1) & (s.sum(1) == 0)
    p = p[keep]
    tm = q[keep, :, 0].reshape(-1, 128)
    hard = repeated(q[keep, :, 1:])
    y = (s[keep, 1:] == s[keep, :1]).astype(float)
    a = score(p, y)
    x = np.zeros((len(p), 4))
    for _ in range(8):
        r, m, u = changed(p.reshape(-1, 128, 4), tm, k, s[keep].flatten(), rng)
        new = score(r.reshape(p.shape), y)
        x += np.stack(
            (
                new,
                m.reshape(-1, 4).mean(1),
                u.reshape(-1, 4).mean(1),
                repeated(r.reshape(-1, 512, 4)),
            ),
            1,
        )
    return np.column_stack((dates[keep], hard, a, x / 8))


def summarize(x):
    n = len(x)
    blocks, j = np.unique(x[:, 0], return_inverse=True)
    counts = np.bincount(j)
    sums = np.bincount(j, weights=x[:, 2] - x[:, 3])
    idx = np.random.default_rng(228).integers(len(blocks), size=(8000, len(blocks)))
    draws = sums[idx].sum(1) / counts[idx].sum(1)
    return dict(
        n=n,
        blocks=len(blocks),
        effective=float(n * n / (counts @ counts)),
        natural=float(x[:, 2].mean()),
        changed=float(x[:, 3].mean()),
        gain=float((x[:, 2] - x[:, 3]).mean()),
        moved=float(x[:, 4].mean()),
        fallback=float(x[:, 5].mean()),
        still_repeated=float(x[:, 6].mean()),
        band=np.quantile(draws, [0.025, 0.975]).tolist(),
        by_block={
            str(int(b)): [int(c), float(s)] for b, c, s in zip(blocks, counts, sums)
        },
    )


def measure(rows):
    out = {}
    for k in [8, 1]:
        rng = np.random.default_rng(801200 + k)
        x = np.concatenate(
            [batch(rows[i : i + 192], k, rng) for i in range(0, len(rows), 192)]
        )
        out[k] = dict(all=summarize(x), repeated=summarize(x[x[:, 1] > 0]))
    return out


def main(tape, pack, target):
    x, by, reserved = parent_runs(tape)
    exc = forbidden(pack)
    panels = {}
    for (p, c), runs in by.items():
        for i, j in runs[1]:
            for k in range(i, j - 511, 512):
                a, b = x[k, 0], x[k + 511, 0]
                if (
                    a < CUT <= b
                    or (b < CUT and p in reserved)
                    or any(a < y and b >= u for u, y in exc[c])
                ):
                    continue
                name = "early" if b < CUT else ("other" if p in reserved else "later")
                panels.setdefault(name, []).append((x[k : k + 512, :], b, p))
    ensure(
        {k: len(v) for k, v in panels.items()}
        == dict(early=15621, later=9901, other=2159),
        "same historical panels",
    )
    save(
        target,
        dict(
            release=sha(ROOT / "release.json"),
            panels={k: measure(v) for k, v in panels.items() if k != "early"},
        ),
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
