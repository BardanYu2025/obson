"""Labels only from calendar matching. Network-free method of moments."""

import numpy as np
import json
import sys
from pathlib import Path
from market import verify, market, addresses, check, digest

LENGTHS = (32, 128, 512)
ALPHA = 0.05 / 12


def flip(x):
    # Reverse the order and reflect prices. Every time slot remains an address.
    a = x[..., :1, :1] + x[..., -1:, 3:4]
    return a - x[..., ::-1, :][..., [3, 2, 1, 0]]


def unit(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(norm > 1e-8, norm, 1.0)


def odd(x):
    y = (x[..., 1] + x[..., 2]) * 0.5
    y = y + y[..., ::-1]
    return unit(y - y.mean(-1, keepdims=True))


def quiet(x):
    width = x[..., 1] - x[..., 2]
    gap = x[..., 1:, 0] - x[..., :-1, 3]
    denom = np.sqrt((width**2).sum(-1) + (gap**2).sum(-1))
    return (abs(x[..., -1, 3] - x[..., 0, 0]) <= 0.5 * denom) & (denom > 1e-8)


def contrast(s):
    # Positive if (p1,q1) and (p2,q2) outrank crossed dates. Ties count half.
    d = s[:, 0, 0] + s[:, 1, 1] - s[:, 0, 1] - s[:, 1, 0]
    return 0.5 + 0.5 * np.where(abs(d) > 1e-10, np.sign(d), 0.0)


def measurements(x):
    # [questions, product, day, 8 pieces, length/8,4]
    n = len(x)
    parts = x.reshape(n, 2, 2, 8, -1, 4)
    h = odd(parts)

    def halves(v):
        return (v[:, :, :, 0:4].mean(-1), v[:, :, :, 4:].mean(-1))

    def dot(q):
        return np.einsum("btij,buij->btui", q[:, 0], q[:, 1])

    a, b = halves(dot(h))
    roll = h.copy()
    for k in [0, 4]:
        roll[:, 1, :, k : k + 4] = np.roll(roll[:, 1, :, k : k + 4], 1, axis=2)
    c, d = halves(dot(roll))
    move = x[..., 3] - np.concatenate([x[..., :1, 0], x[..., :-1, 3]], axis=3)
    width = parts[..., 1] - parts[..., 2]

    def sim(v):
        v = unit(v)
        return v[:, 0] @ v[:, 1].swapaxes(1, 2)

    trend = x[..., -1, 3] - x[..., 0, 0]
    price = (x - x[..., :1, :1]).reshape(n, 2, 2, -1)
    val = dict(
        interaction=a * b,
        shift=c * d,
        first=a,
        last=b,
        additive=(a + b) / 2,
        trend=trend[:, 0, :, None] * trend[:, 1, None, :],
        activity=sim(width.sum(-1)),
        raw=sim(price),
        move=sim(move),
        square=sim(move) ** 2,
    )
    # Weight both dates equally and make inclusion invariant to swapping days or roles.
    q = quiet(x).all(axis=2).any(axis=1)
    return {k: contrast(v) for k, v in val.items()}, q


def screen(tape, rows, n):
    t, p, q, *cols = zip(*rows)
    t, p, q = np.asarray(t), np.asarray(p), np.asarray(q)
    starts = np.asarray(cols).T.reshape(-1, 2, 2)
    batches = []
    for i in range(0, len(rows), 256):
        x = tape[starts[i : i + 256, ..., None] + np.arange(n), 1:]
        check((x > 0).all())
        batches.append(measurements(np.log(x.astype(float)) * 10000))
    metrics = {k: np.concatenate([v[k] for v, _ in batches]) for k in batches[0][0]}
    quiet_case = np.concatenate([f for _, f in batches])

    def stats(flag):
        b, idx, cnt = np.unique(t[flag], return_inverse=True, return_counts=True)
        ps = np.unique(np.r_[p[flag], q[flag]])
        if len(ps) < 2 or len(b) < 2:
            return dict(passed=False, n=int(flag.sum()), eligible=False)
        eff = float(sum(cnt) ** 2 / (cnt @ cnt))
        support = flag.sum() >= 1000 and len(ps) >= 12 and eff >= 24
        w = np.random.default_rng(19501).multinomial(
            len(b), np.ones(len(b)) / len(b), size=24000
        )
        w = w / (w @ cnt)[:, None]

        def interval(v):
            vals = np.bincount(idx, weights=v[flag])
            low, high = np.quantile(w @ vals, [ALPHA, 1 - ALPHA])
            leave = ((vals.sum() - vals) / (flag.sum() - cnt)).min()
            touch = []
            omit = []
            for product in ps:
                mask = (p == product) | (q == product)
                touch.append(v[mask & flag].mean())
                if np.any(~mask & flag):
                    omit.append(v[~mask & flag].mean())
            mean = float(v[flag].mean())
            return dict(
                mean=mean,
                low=float(low),
                high=float(high),
                product_equal=float(np.mean(touch)),
                omit_time=float(leave),
                omit_product=float(min(omit, default=-1)),
                passed=bool(
                    mean >= 0.02
                    and min(low, leave, np.mean(touch), min(omit, default=-1)) > 0
                ),
            )

        hit = metrics["interaction"]
        random = interval(hit - 0.5)
        shift = interval(hit - metrics["shift"])
        return dict(
            n=int(flag.sum()),
            products=ps.tolist(),
            blocks=b.tolist(),
            counts=cnt.tolist(),
            effective=eff,
            eligible=bool(support),
            vs_random=random,
            vs_shift=shift,
            scores={k: float(v[flag].mean()) for k, v in metrics.items()},
            passed=bool(support and random["passed"] and shift["passed"]),
        )

    return dict(
        schedule=digest(rows),
        all=stats(np.ones(len(rows), bool)),
        quiet=stats(quiet_case),
    )


def main(folder):
    code = verify()
    tape, _, _ = market(folder)
    out = {}
    for n in LENGTHS:
        rows = addresses(folder, tape, n)
        out[n] = screen(tape, rows, n)
    good = [k for k, v in out.items() if v["all"]["passed"] and v["quiet"]["passed"]]
    return dict(
        release=code,
        train_only=True,
        local_real_network=False,
        by_length=out,
        good=good,
        alpha=ALPHA,
        passed=bool(len(good) >= 2 and 512 in good),
    )


if __name__ == "__main__":
    with Path(sys.argv[2]).open("x") as f:
        json.dump(main(Path(sys.argv[1])), f, indent=2, allow_nan=False)
        f.write("\n")
