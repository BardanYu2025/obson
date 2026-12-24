"""Market arithmetic only. Array operations, no tensor library or models."""

import sys
from pathlib import Path
import numpy as np
from .identity import CFG, ROOT, emit, read, sha, verify

N = CFG["n"]
KEYS = ["zero", "local", "bag", "amplitude", "order"]
PAIRS = [
    ("bag", "local"),
    ("amplitude", "bag"),
    ("order", "amplitude"),
    ("order", "local"),
]


def minute(day):
    return int(np.datetime64(day, "m").astype(int))


def windows(runs, tape, period, total):
    ids = []
    symbols = []
    for sym, _, step, part, start, count in runs:
        if step == period and part == "train":
            pos = range(start, start + count - N + 1, N)
            ids.extend(pos)
            symbols.extend([sym] * len(pos))
    ids = np.asarray(ids)
    assert len(ids) == total and (np.diff(ids) >= N).all()
    begin, end = tape[ids, 0], tape[ids + N - 1, 0] + period - 1
    cutoff = minute(CFG["split"])
    assert ((end >= begin) & (end < minute(CFG["limit"]))).all()
    names, prod = np.unique(symbols, return_inverse=True)
    return ids, names, prod, end, end < cutoff, begin >= cutoff


def aggregate(loss, groups):
    key, inv, count = np.unique(groups, return_inverse=True, return_counts=True)
    sums = np.column_stack([np.bincount(inv, weights=x) for x in loss.T])
    return key, count, sums


def tabulate(loss, group):
    keys, n, sums = aggregate(loss, group)
    return {
        str(k): dict(n=int(b), means=dict(zip(KEYS, (t / b).tolist())))
        for k, b, t in zip(keys, n, sums)
    }


def statistics(loss, end, symbols, fold):
    slot = (end - minute(CFG["split"])) // (CFG["group_days"] * 1440)
    blocks, count, sums = aggregate(loss, slot)
    eff = float(count.sum()) ** 2 / float(count @ count)
    year = np.where(end < minute(CFG["year"]), 2021, 2022)
    covered = bool(
        eff >= CFG["min_groups"]
        and len(np.unique(year)) == 2
        and len(np.unique(fold)) == CFG["folds"]
    )
    rng = np.random.default_rng(CFG["seed"])
    take = rng.integers(len(count), size=(CFG["draws"], len(count)))
    boot = sums[take].sum(1)
    tail = np.quantile(loss, 0.95, axis=0)
    avg = loss.mean(0)
    assert (boot > 0).all() and (tail > 0).all()
    parts = dict(
        year=tabulate(loss, year),
        fold=tabulate(loss, fold),
        product=tabulate(loss, symbols),
    )
    contrasts = {}
    for a, b in PAIRS:
        i, j = KEYS.index(a), KEYS.index(b)
        reduce = 1.0 - avg[i] / avg[j]
        diff = 1.0 - boot[:, i] / boot[:, j]
        ci = np.quantile(diff, [0.025, 0.975])
        good = {
            k: sum(v["means"][a] < v["means"][b] for v in table.values())
            for k, table in parts.items()
        }
        stable = (
            covered
            and ci[0] > 0
            and good["fold"] == CFG["folds"]
            and good["year"] == 2
            and tail[i] <= tail[j] * (1 + 0.02)
        )
        contrasts[a + "_vs_" + b] = dict(
            relative=float(reduce),
            interval=ci.tolist(),
            tail_increase=float(tail[i] / tail[j] - 1),
            positive=good,
            stable=bool(stable),
        )

    q = contrasts["order_vs_amplitude"]
    return dict(
        n=len(loss),
        means=dict(zip(KEYS, avg.tolist())),
        effective=eff,
        blocks=np.column_stack([blocks, count, sums]).tolist(),
        contrasts=contrasts,
        qualifies=bool(
            q["stable"]
            and q["relative"] >= 0.01
            and contrasts["order_vs_local"]["stable"]
        ),
        **parts,
    )


def adjacent(x):
    n = x.shape[-1]
    # Expected product under a uniform permutation, without replacement.
    unordered = (x.sum(-1) ** 2 - (x * x).sum(-1)) / (n * (n - 1))
    return (x[..., 1:] * x[..., :-1]).mean(-1) - unordered


def fractions(raw):
    o, h, low, c = raw.transpose(2, 0, 1)
    assert (
        (low > 0).all()
        and (h >= np.maximum(o, c)).all()
        and (low <= np.minimum(o, c)).all()
    )
    return (c - o) / np.maximum(1, h - low)


def data(u):
    # 4 disjoint 128-bar queries per full window; average within the 512.
    v = u.reshape(-1, 4, 128)
    a, b, y = [v[:, :, j:63:3] for j in (0, 1, 2)]
    g = v[:, :, 64:128]
    entries = [
        np.ones_like(a),
        a,
        b,
        abs(a),
        abs(b),
        np.sign(a),
        np.sign(b),
        a * b,
        a * a,
        b * b,
        a * a * b,
        a * b * b,
    ]
    limits = [len(entries)]
    for group in [
        [
            g.mean(2),
            abs(g).mean(2),
            (g * g).mean(2),
            np.sign(g).mean(2),
            (g != 0).mean(2),
        ],
        [adjacent(abs(g)), adjacent((g != 0).astype(float))],
        [adjacent(g), adjacent(np.sign(g))],
    ]:
        for val in group:
            entries.extend(
                [val[:, :, None] * t for t in (np.ones_like(a), a, b, np.sign(b))]
            )
        limits.append(len(entries))
    return (
        np.stack(entries, -1).reshape(-1, 84, len(entries)),
        y.reshape(-1, 84),
        limits,
    )


def calc(tape, ids, steps=256):
    for j in range(0, len(ids), steps):
        sel = ids[j : j + steps]
        raw = tape[sel[:, None] + np.arange(N)]
        assert (np.diff(raw[:, :, 0], axis=1) > 0).all()
        yield j, data(fractions(raw[:, :, 1:]))


def analyze(tape, runs, period, total):
    ids, names, prod, end, prior, later = windows(runs, tape, period, total)
    folds = prod % 4
    losses = np.full((len(ids), len(KEYS)), np.nan)
    # Pool normal equations once per held-out product fold.
    xx = np.zeros((4, 48, 48))
    xy = np.zeros((4, 48))
    early = np.where(prior)[0]
    for j, (x, y, dims) in calc(tape, ids[early]):
        f = folds[early[j : j + len(x)]]
        for i in range(4):
            a = x[f == i].reshape(-1, 48)
            xx[i] += a.T @ a
            xy[i] += a.T @ y[f == i].ravel()
    cond = []
    for i in range(4):
        assert not np.intersect1d(
            prod[prior & (folds != i)], prod[later & (folds == i)]
        ).size
        A = xx[np.arange(4) != i].sum(0)
        rhs = xy[np.arange(4) != i].sum(0)
        cond.append(float(np.linalg.cond(A)))
        coeff = np.zeros((48, 5))
        for col, d in enumerate(dims, 1):
            coeff[:d, col] = np.linalg.lstsq(A[:d, :d], rhs[:d], rcond=1e-12)[0]
        late = np.where(later & (folds == i))[0]
        for j, (x, y, _) in calc(tape, ids[late]):
            losses[late[j : j + len(x)]] = ((x @ coeff - y[:, :, None]) ** 2).mean(1)
    assert np.isfinite(losses[later]).all()
    q = statistics(losses[later], end[later], names[prod[later]], folds[later])
    q.update(
        prior=int(prior.sum()),
        skipped=int((~prior & ~later).sum()),
        condition=cond,
        dimensions=dims,
    )
    return q


def main(src, mode):
    release = verify()
    for f, r in read(ROOT / "configs/tape.json").items():
        assert (src / f).stat().st_size == r["bytes"] and sha(src / f) == r["sha256"]
    tape = np.memmap(src / "bars.i8", dtype="<i8", mode="r").reshape(-1, 5)
    runs = read(src / "runs.json")
    result = dict(release=release, periods={}, keys=KEYS)
    for k, total in CFG["sources"].items():
        z = analyze(tape, runs, int(k), total)
        result["periods"][k] = z
        print(k, z["n"], z["qualifies"], z["means"], flush=True)
    if mode == "run":
        emit("market.json", result)
    else:
        assert read(ROOT / "reports/20261224_cpu/market.json") == result
        emit(
            "market-replay.json",
            dict(
                release=release,
                all_fields_equal=True,
                result_sha=sha(ROOT / "reports/20261224_cpu/market.json"),
            ),
        )


if __name__ == "__main__":
    assert sys.argv[2] in ("run", "replay")
    main(Path(sys.argv[1]), sys.argv[2])
