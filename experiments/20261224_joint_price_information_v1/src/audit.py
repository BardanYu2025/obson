"""Paired price arithmetic. All input tapes stay read-only."""

from itertools import product
from pathlib import Path
import sys

import numpy as np

from .identity import CFG, ROOT, emit, read, sha, verify

N = CFG["width"]
A = CFG["start"]
B = CFG["history"]
K = N - A - 1
LABELS = np.array(list(product((-1, 1), repeat=2)), dtype=np.int64)
NAMES = CFG["methods"]


def walsh(a):
    y = a.copy()
    n = y.shape[-1]
    size = 1
    while size < n:
        pair = y.reshape(-1, 2, size)
        left, right = pair[:, 0].copy(), pair[:, 1].copy()
        pair[:, 0], pair[:, 1] = left + right, left - right
        size *= 2
    return y


def counterexample():
    x = np.tile([100, 102, 98, 100], (4, N, 1))
    x[:, [60, 480], 1:3] += LABELS[:, :, None]
    y = LABELS.prod(axis=1)
    # Unequal nonzero weights avoid exact cancellation when H and L move together.
    units = np.array([1, 2, 1, 1])
    z = walsh((x * units).reshape(4, -1)).astype("<f4")
    z = np.frombuffer(z.tobytes(), dtype="<f4").reshape(4, -1)
    p = walsh(z) / (4 * N)
    assert np.array_equal(p.reshape(x.shape) / units, x)
    assert not np.any(y @ z) and y.sum() == 0
    assert (z[0] != z[1]).all() and (z[0] != z[2]).all()
    # U,D=(2+s,2-s); map each symbol to actual OHLC before constructing histograms.
    cases = np.asarray(list(product((-1, 1), repeat=3)))
    parity = cases.prod(1)
    same = np.all(cases == cases[:, :1], axis=1)
    zig = (cases[:, 0] != cases[:, 1]) & (cases[:, 1] != cases[:, 2])
    tape = np.tile([100, 102, 98, 100], (8, 3, 1))
    tape[:, :, 1:3] += cases[:, :, None]

    def histogram(ix, fields):
        return sorted(tuple(t) for t in tape[ix][:, fields].reshape(ix.sum(), -1))

    for i in range(3):
        assert histogram(same, [i]) == histogram(zig, [i])
        for j in range(i + 1, 3):
            ij = [i, j]
            assert histogram(parity > 0, ij) == histogram(parity < 0, ij)
    assert histogram(same, [0, 1]) != histogram(zig, [0, 1])
    assert histogram(parity > 0, [0, 1, 2]) != histogram(parity < 0, [0, 1, 2])
    return dict(
        mixed_dimension=z.shape[1],
        full_prices_equal=True,
        minimum_affine_mse=float(y @ y / len(y)),
        equal_singles_different_paths=True,
        equal_pairs_different_triples=True,
    )


def direction(x):
    o, h, lo, c = x.transpose(2, 0, 1)
    return np.sign(h + lo - o - c)


def public(x):
    """No assignment of the upper vs lower excess."""
    o, h, lo, c = x.transpose(2, 0, 1)
    return np.stack([o, c, h - lo, abs(h + lo - o - c)], axis=2)


def inputs(prior, visible, time, step):
    # No full quotes at the hidden positions enter the writer, even their neighbors.
    assert prior.shape[1] == B and visible.shape[1] == K + 1
    o, c, span, mag = visible.transpose(2, 0, 1)
    body = np.sign(c - o) + 1
    k = 3 * body[:, :-1] + body[:, 1:]
    k = 3 * k + np.sign(np.diff(o + c)) + 1
    k = 3 * k + np.sign(np.diff(span)) + 1
    valid = (mag[:, :-1] > 0) & (mag[:, 1:] > 0) & (np.diff(time) == step)
    # Center vs a random permutation of these same values; zeros included.
    y = direction(prior)
    excess = B * (y[:, :-1] * y[:, 1:]).sum(1) - (y.sum(1) ** 2 - (y * y).sum(1))
    return k, valid, (excess > 0).astype(int)


def averages(ix, y, size):
    count = np.bincount(ix, minlength=size)
    return np.divide(
        np.bincount(ix, y, minlength=size),
        count,
        out=np.full(size, np.nan),
        where=count > 0,
    )


def tables(k, prod, bg, ok, signs, nprod):
    """Empirical moments in the pre-2019 partition only."""
    rows, cols = np.nonzero(ok)
    basic = k[rows, cols]
    detail = 81 * prod[rows] + basic
    s, t = signs[rows, cols], signs[rows, cols + 1]
    size = 81 * nprod
    stats = []
    for y in [s, t, s * t]:
        fallback = averages(basic, y, 81)
        fallback = np.where(np.isfinite(fallback), fallback, y.mean())
        values = averages(detail, y, size)
        stats.append(np.where(np.isfinite(values), values, np.tile(fallback, nprod)))
    a, b, c = np.array(stats).repeat(2, axis=1)
    h = averages(detail * 2 + bg[rows], s * t, 2 * size)
    h = np.where(np.isfinite(h), h, c)
    h = np.clip(h, abs(a + b) - 1, 1 - abs(a - b))
    return np.stack([np.column_stack([a, b, e]) for e in (a * b, c, h)])


def record(x, m):
    """Lossless arithmetic comparator, not a proposed learned price map."""
    assert x.shape == (len(x), N, 4) and m.shape == (len(x), K, 3)
    v = x.reshape(len(x), -1)
    assert v.min() >= 0 and v.max() < 2**36
    z = np.zeros((len(x), 4096), dtype="<f4")
    z[:, :2048] = v % 2**24
    z[:, 2048:3072] = (v[:, ::2] >> 24) + ((v[:, 1::2] >> 24) << 12)
    z[:, 3072 : 3072 + 3 * K] = m.reshape(len(x), -1)
    return z.tobytes()


def reopen(blob):
    z = np.frombuffer(blob, dtype="<f4").reshape(-1, 4096)
    high = z[:, 2048:3072].astype(np.int64)
    q = z[:, :2048].astype(np.int64)
    q[:, ::2] += (high % 4096) << 24
    q[:, 1::2] += (high >> 12) << 24
    return q.reshape(-1, N, 4), z[:, 3072 : 3072 + 3 * K].reshape(-1, K, 3).astype(
        float
    )


def probabilities(m):
    a, b, c = m.T
    i, j = LABELS.T
    p = (1 + np.outer(a, i) + np.outer(b, j) + np.outer(c, i * j)) / 4
    # Three independently rounded FP32 moments contribute at most 3*2^-25/4.
    assert np.all(p >= -3 * 2**-27) and np.max(abs(p.sum(1) - 1), initial=0) < 1e-12
    return p


def aggregate(rows, score, n):
    cnt = np.bincount(rows, minlength=n)
    return np.bincount(rows, weights=score, minlength=n) / np.maximum(1, cnt)


def observe(m, ok, truth, coef):
    """Use only reloaded moments. Labels do not enter the design matrix."""
    n = len(m)
    r, t = np.nonzero(ok)
    p = probabilities(m[r, t])
    code = (truth[r, t] > 0) * 2 + (truth[r, t + 1] > 0)
    pair = aggregate(r, (p * p).sum(1) + 1 - 2 * p[np.arange(len(r)), code], n)
    r, t = np.nonzero(ok[:, :-1] & ok[:, 1:])
    design = np.column_stack([np.ones(len(r)), m[r, t], m[r, t + 1]])
    y = (
        (truth[r, t] != truth[r, t + 1]) & (truth[r, t + 1] != truth[r, t + 2])
    ).astype(float)
    if coef is None:
        w = 1.0 / np.bincount(r)[r]
        return (design.T * w) @ design, (design.T * w) @ y
    pred = design @ coef
    return np.column_stack([pair, aggregate(r, (pred - y) ** 2, n)])


def minute(day):
    return int(np.datetime64(day, "m").astype(int))


def inference(loss, valid, end, product_id, count):
    rows = np.flatnonzero(valid)
    assert len(rows)
    err = loss[rows]
    when = end[rows]
    slot = (when - minute(CFG["cuts"][1])) // (1440 * CFG["block_days"])
    blocks, inv, size = np.unique(slot, return_inverse=True, return_counts=True)
    sums = np.column_stack([np.bincount(inv, weights=y) for y in err.T])
    eff = float(size.sum()) ** 2 / float(size @ size)
    years = [when < minute(CFG["split"]), when >= minute(CFG["split"])]
    covered = bool(eff >= CFG["min_blocks"] and all(q.any() for q in years))
    rng = np.random.default_rng(CFG["seed"])
    take = rng.integers(len(size), size=(CFG["draws"], len(size)))
    draws = sums[take].sum(1) / size[take].sum(1)[:, None]
    diffs = {}
    for j in [1, 2]:
        diff = err[:, j - 1] - err[:, j]
        by_year = [float(diff[q].mean()) if q.any() else None for q in years]
        ci = np.quantile(draws[:, j - 1] - draws[:, j], [0.025, 0.975])
        diffs[NAMES[j]] = dict(
            gain=float(diff.mean()),
            interval=ci.tolist(),
            by_year=by_year,
            supported=bool(covered and ci[0] > 0 and min(by_year) > 0),
        )
    return dict(
        means=dict(zip(NAMES, err.mean(0).tolist())),
        n=len(rows),
        cases=int(count[rows].sum()),
        products=len(np.unique(product_id[rows])),
        covered=covered,
        effective=eff,
        deltas=diffs,
        blocks=np.column_stack([blocks, size, sums]).tolist(),
    )


def analyze(tape, runs, step, total):
    ids, names = [], []
    for symbol, _, period, part, start, n in runs:
        if period == step and part == "train":
            slots = range(start, start + n - N + 1, N)
            ids.extend(slots)
            names.extend([symbol] * len(slots))
    ids = np.asarray(ids)
    assert len(ids) == total and (np.diff(ids) >= N).all()
    symbols, prod = np.unique(names, return_inverse=True)
    limits = [minute(s) for s in CFG["cuts"]]
    begin, end = tape[ids, 0], tape[ids + N - 1, 0] + step - 1
    left, right = (np.searchsorted(limits, t, "right") for t in (begin, end))
    assert right.max() < 3
    # The early frequency estimator only sees stage 0; later stages only look up.
    counts, coefs, lookup = [], None, None
    restored = 0
    for stage in range(3):
        ix = np.flatnonzero((left == stage) & (right == stage))
        assert len(ix)
        p = prod[ix]
        mats = np.zeros((3, 7, 7))
        vecs = np.zeros((3, 7))
        loss = np.zeros((len(ix), 3, 2))
        cnt = np.zeros((len(ix), 2), dtype=int)
        pool = []
        for j in np.array_split(np.arange(len(ix)), (len(ix) + 127) // 128):
            allrows = tape[ids[ix[j], None] + np.arange(N)]
            x = allrows[:, :, 1:]
            key, ok, bg = inputs(x[:, :B], public(x[:, A:]), allrows[:, A:, 0], step)
            truth = direction(x[:, A:])
            cnt[j, 0] = ok.sum(1)
            cnt[j, 1] = (ok[:, :-1] & ok[:, 1:]).sum(1)
            if stage == 0:
                pool.append((key, p[j], bg, ok, truth))
                continue
            assert lookup is not None
            assert stage == 1 or coefs is not None
            address = (p[j, None] * 81 + key) * 2 + bg[:, None]
            for arm in range(3):
                decoded, m = reopen(record(x, lookup[arm][address]))
                assert np.array_equal(decoded, x)
                if arm == 0:
                    common = m[:, :, :2].copy()
                else:
                    assert np.array_equal(common, m[:, :, :2])
                restored += len(x)
                if stage == 1:
                    mat, vec = observe(m, ok, truth, None)
                    mats[arm] += mat
                    vecs[arm] += vec
                else:
                    loss[j, arm] = observe(m, ok, truth, coefs[arm])
        counts.append(
            dict(
                total=len(ix),
                eligible=(cnt > 0).sum(0).tolist(),
                cases=cnt.sum(0).tolist(),
            )
        )
        if stage == 0:
            lookup = tables(*(np.concatenate(q) for q in zip(*pool)), len(symbols))
        if stage == 1:
            coefs = np.stack(
                [np.linalg.pinv(q, rcond=1e-10) @ y for q, y in zip(mats, vecs)]
            )
    summary = {
        key: inference(loss[:, :, i], cnt[:, i] > 0, end[ix], p, cnt[:, i])
        for i, key in enumerate(("pair", "triple"))
    }
    return dict(
        counts=counts,
        skipped=int((left != right).sum()),
        restored=restored,
        readers=coefs.tolist(),
        **summary,
        joint_or_history={
            arm: all(s["deltas"][arm]["supported"] for s in summary.values())
            for arm in NAMES[1:]
        },
    )


def main(src):
    release = verify()
    for f, r in read(ROOT / "configs/tape.json").items():
        assert (src / f).stat().st_size == r["bytes"] and sha(src / f) == r["sha256"]
    tape = np.memmap(src / "bars.i8", dtype="<i8", mode="r").reshape(-1, 5)
    runs = read(src / "runs.json")
    cases = counterexample()
    periods = {}
    for step, total in CFG["periods"].items():
        r = analyze(tape, runs, int(step), total)
        periods[step] = r
        print(
            step,
            r["joint_or_history"],
            r["pair"]["means"],
            r["triple"]["means"],
            flush=True,
        )
    emit("result.json", dict(release=release, counterexample=cases, periods=periods))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
