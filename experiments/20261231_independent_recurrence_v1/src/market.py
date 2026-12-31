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


def measure(rows):
    q = np.stack([t[0] for t in rows])
    time = np.array([int(t[1]) for t in rows]) // (28 * 1440)
    prod = np.array([t[2] for t in rows])
    hard = repeated(q)
    p = q.reshape(len(q), 4, 128, 4)
    s = marks(p)
    ok = (s != 0).all(-1) & (s.sum(-1) == 0)
    label = (s[:, 1:] == s[:, :1]).astype(float)
    x = np.log(p)
    mid = (x[..., 1] + x[..., 2]) * 0.5
    tests = dict(
        net=np.sign(p[:, :, -1, 3] - p[:, :, 0, 0])[..., None],
        body=x[..., 3] - x[..., 0],
        path=mid - mid.mean(2, keepdims=True),
    )
    stats = {}
    for k, a in tests.items():
        score = prediction(a)
        ties = score >= score.max(-1, keepdims=True) - 1e-10
        stats[k] = (ties * label).sum(-1) / ties.sum(-1)
    results = {}
    for name, mask in [("all", np.ones(len(q), bool)), ("repeated", hard)]:
        use = mask & ok
        if not use.any():
            results[name] = dict(total=int(mask.sum()), n=0)
            continue
        blocks, idx = np.unique(time[use], return_inverse=True)
        counts = np.bincount(idx)
        total = int(use.sum())
        effective = float(total**2 / (counts @ counts))
        rng = np.random.default_rng(227)
        samples = rng.integers(len(blocks), size=(4000, len(blocks)))
        lower = {}
        for target in ("path", "body"):
            diff = (stats[target] - stats["net"])[use]
            sums = np.bincount(idx, weights=diff)
            draws = sums[samples].sum(1) / counts[samples].sum(1)
            lower[target] = float(np.quantile(draws, 0.025))
        results[name] = dict(
            n=total,
            total=int(mask.sum()),
            products=int(len(set(prod[use]))),
            blocks=len(blocks),
            effective=effective,
            mean={k: float(v[use].mean()) for k, v in stats.items()},
            lower=lower,
            by_block={str(k): int(n) for k, n in zip(blocks, counts)},
        )
    return results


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
                panels.setdefault(name, []).append((x[k : k + 512, 1:], b, p))
    ensure(
        {k: len(v) for k, v in panels.items()}
        == dict(early=15621, later=9901, other=2159),
        "same historical panels",
    )
    save(
        target,
        dict(
            release=sha(ROOT / "release.json"),
            panels={k: measure(v) for k, v in panels.items()},
        ),
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
