"""Pure price arithmetic, no real network inputs, gradients, weights or learned rules."""

from pathlib import Path
import numpy as np
import sys
from frames import parent_runs, forbidden, CUT
from base import save, ensure, ROOT, sha, read
from zoom import (
    layout,
    outcomes,
    rules,
    summarize,
    aggregate,
    choose,
    payoff,
    chance_bound,
    conditional_null,
    recoverable,
)


def repeated(x):
    high = x[:, :, 1].max(1)
    low = x[:, :, 2].min(1)
    s = np.sign(2 * x[:, :, 3] - high[:, None] - low[:, None])
    return (4 * abs(x[:, -1, 3] - x[:, 0, 0]) <= high - low) & np.asarray(
        [np.count_nonzero(np.diff(row[row != 0])) >= 4 for row in s]
    )


def compute(tape):
    x = layout(tape)
    g, b = outcomes(tape)
    prior = rules(x)
    null = conditional_null(tape)
    all_scores = summarize(g, b, dict(prior, histogram=null))
    sel = choose(prior["center"])
    no_query = (sel.sum(1, keepdims=True) - sel) / 3
    raw = payoff(sel, g - null)
    shifted = payoff(no_query, g - null)
    return dict(
        all_scores=all_scores,
        stats=np.column_stack(
            (
                raw,
                shifted,
                payoff(sel, g),
                payoff(no_query, g),
                payoff(sel, b),
                payoff(no_query, b),
                chance_bound(tape),
                recoverable(tape),
            )
        ),
        hard=repeated(tape.reshape(len(tape), -1, 4)),
    )


def assess(dates, rows, stat):
    out = aggregate(rows)
    u, idx = np.unique(dates, return_inverse=True)
    n = np.bincount(idx)
    out["blocks"] = len(u)
    out["effective"] = float(n.sum() ** 2 / (n @ n))
    ensure(len(u) > 0 and min(n) > 0, "dates")
    out["precision_floor"] = float(stat[:, 8].sum() / rows["best"][:, 0].sum())
    agg = np.column_stack((stat[:, :8], rows["best"][:, 0], rows["best_return"][:, 1]))
    by = np.zeros((len(u), agg.shape[-1]))
    np.add.at(by, idx, agg)
    draws = np.random.default_rng(62315).multinomial(
        len(u), np.full(len(u), 1 / len(u)), 4000
    )

    def terms(a):
        return np.stack(
            (
                (a[..., 0] - a[..., 1]) / a[..., 8],
                (a[..., 2] - a[..., 3]) / a[..., 8],
                (a[..., 4] - a[..., 5]) / a[..., 9],
                1 - a[..., 7] / a[..., 6],
            ),
            -1,
        )

    est = terms(by.sum(0))
    lo, hi = np.quantile(terms(draws @ by), [0.025, 0.975], axis=0)
    out["contrast"] = {
        k: dict(mean=float(a), low=float(l), high=float(h))
        for k, a, l, h in zip(
            ("over_permutation", "switch", "other_use", "bound"), est, lo, hi
        )
    }
    out["sums"] = dict(zip(map(str, u), by.tolist()))
    return out


def stats(items, width):
    tape = np.stack([v[0][-32 * width :] for v in items])
    q = tape[:, :, 1:].reshape(-1, 32, width, 4)
    ensure(q.min() > 0, "bad quote")
    tm = tape[:, :, 0].reshape(-1, 32, width)
    continuous = (np.diff(tm, axis=2) == 1).all((1, 2))
    dates = tape[:, -1, 0] // (28 * 1440)
    chunks = [compute(q[i : i + 192]) for i in range(0, len(q), 192)]
    rows = {
        k: np.concatenate([v["all_scores"][k] for v in chunks])
        for k in chunks[0]["all_scores"]
    }
    scores = np.concatenate([z["stats"] for z in chunks])
    hard = np.concatenate([z["hard"] for z in chunks])
    out = {}
    for key, ok in [
        ("all", np.ones(len(q), bool)),
        ("repeated", hard),
        ("within_clock", continuous),
    ]:
        if (
            ok.sum() >= 100
            and len(np.unique(dates[ok])) >= 12
            and rows["best_return"][ok, 1].sum() > 0
        ):
            out[key] = assess(
                dates[ok], {k: x[ok] for k, x in rows.items()}, scores[ok]
            )
        else:
            out[key] = dict(n=int(ok.sum()), inconclusive=True)
    out["products"] = sorted(set(r[2] for r in items))
    return out


def main(tape, pack, target):
    for file, v in read(ROOT / "release.json")["files"].items():
        ensure(sha(ROOT / file) == v, file)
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
        "panels",
    )
    out = {
        k: {str(w): stats(panels[k], w) for w in (16, 8)} for k in ("later", "other")
    }
    save(target, dict(release=sha(ROOT / "release.json"), panels=out))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
