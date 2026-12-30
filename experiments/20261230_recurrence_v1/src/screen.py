"""One preregistered market arithmetic screen. No real weights are accepted."""

import sys
import json
import hashlib
from pathlib import Path
import numpy as np
from market import market, schedule, verify, check
from relation import COUNTS, scores, accuracy, sideways

MAIN = (
    "raw",
    "raw_square",
    "level",
    "level_square",
    "local",
    "local_square",
    "product",
    "flow",
    "activity",
    "bend",
    "scramble",
)
ALPHA = 0.05 / (2 * (len(MAIN) + 1))
MIN_GAIN = 0.02


def collect(batches, seed):
    rng = np.random.default_rng(seed)
    out, flags = {}, []
    for x in batches:
        flags.append(sideways(x))
        scored = {}
        for n in COUNTS:
            perm = np.argsort(rng.random((len(x), n)), axis=1)
            scored[n] = scores(x, n, perm)
        # Main question: one ordering before seeing the three hidden rankings.
        joint = {
            k: sum(y[k] for y, _ in scored.values()) / len(COUNTS) for k in scored[8][0]
        }
        # Also score a scale not included in the ranking.
        cross = {k: (scored[8][0][k] + scored[32][0][k]) / 2 for k in joint}
        for k, v in joint.items():
            out.setdefault(("common", k), []).append(
                np.mean([accuracy(v, a) for _, a in scored.values()], axis=0)
            )
            out.setdefault(("unseen16", k), []).append(
                accuracy(cross[k], scored[16][1])
            )
            for n, (one, a) in scored.items():
                out.setdefault((str(n), k), []).append(accuracy(one[k], a))
    return {key: np.concatenate(arr) for key, arr in out.items()}, np.concatenate(flags)


def estimates(a, flags, blocks=None, prod=None):
    result = {}
    for name, ix in [("all", np.ones(len(flags), bool)), ("sideways", flags)]:
        counts = int(ix.sum())
        means = {}
        for (scale, method), v in a.items():
            means.setdefault(scale, {})[method] = float(v[ix].mean())
        report = dict(n=counts, accuracy=means)
        result[name] = report
        if blocks is None:
            continue
        t, inv, n = np.unique(blocks[ix], return_inverse=True, return_counts=True)
        p, pi, pc = np.unique(prod[ix], return_inverse=True, return_counts=True)
        eff = float(n.sum() ** 2 / (n @ n))
        draws = np.random.default_rng(19403).multinomial(
            len(t), np.full(len(t), 1 / len(t)), size=24000
        )
        w = draws / (draws @ n)[:, None]

        def bound(v):
            b = np.bincount(inv, weights=v)
            low, hi = np.quantile(w @ b, [ALPHA, 1 - ALPHA])
            leave = ((b.sum() - b) / (len(v) - n)).min()
            equal = (np.bincount(pi, weights=v) / pc).mean()
            return dict(
                mean=float(v.mean()),
                low=float(low),
                high=float(hi),
                omit_min=float(leave),
                product_equal=float(equal),
                passed=bool(v.mean() >= MIN_GAIN and min(low, equal, leave) > 0),
            )

        f = a["common", "relation"][ix]
        comparisons = {k: bound(f - a["common", k][ix]) for k in MAIN}
        comparisons["unseen16_vs_chance"] = bound(a["unseen16", "relation"][ix] - 0.5)
        enough = counts >= 1000 and len(p) >= 20 and eff >= 16
        report.update(
            blocks=t.tolist(),
            block_counts=n.tolist(),
            products=p.tolist(),
            effective_blocks=eff,
            comparisons=comparisons,
            eligible=enough,
            passed=enough and all(v["passed"] for v in comparisons.values()),
        )
    return result


def quotes(tape, table):
    for start in range(0, len(table), 32):
        raw = tape[table[start : start + 32, :, None] + np.arange(512), 1:]
        check(np.all(raw > 0))
        yield np.log(raw.astype(float)) * 10000


def null():
    rng = np.random.default_rng(19404)
    for _ in range(64):
        inc = rng.standard_normal((32, 9, 512, 3))
        close = np.cumsum(inc[..., 0], axis=2)
        opening = close - inc[..., 0]
        yield np.stack(
            [
                opening,
                np.maximum(close, opening) + 0.25 * abs(inc[..., 1]),
                np.minimum(close, opening) - 0.25 * abs(inc[..., 2]),
                close,
            ],
            axis=-1,
        )


def run(folder):
    code = verify()
    tape, early, late = market(folder)
    ix, t, p = schedule(tape, early, late)
    a, flag = collect(quotes(tape, ix), 19402)
    real = estimates(a, flag, t, p)
    bench = estimates(*collect(null(), 19405))
    return dict(
        release=code,
        schedule=hashlib.sha256(ix.tobytes()).hexdigest(),
        pool=len(early),
        queries=len(late),
        training_only=True,
        real_models=False,
        alpha=ALPHA,
        screen=real,
        random_walk=bench,
        repeatable=all(x["passed"] for x in real.values()),
    )


if __name__ == "__main__":
    with Path(sys.argv[2]).open("x") as out:
        json.dump(run(Path(sys.argv[1])), out, indent=2, allow_nan=False)
        out.write("\n")
