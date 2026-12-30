"""Labels only from calendar matching. Network-free method of moments."""

import numpy as np
import json
import sys
from pathlib import Path
from market import verify, market, addresses, check, digest

LENGTHS = (32, 128, 512)
ALPHA = 0.05 / 30


PREVIOUS = {
    32: [
        "463ea4b24b2dfb0447c9069a074904ba3c1f13ecae2ebee75ec92ae5a16dda5c",
        0.5328701330751562,
        0.5297911382157698,
    ],
    128: [
        "be28259d7359d3ffdb5766932070a16435f1e0c46d672d0bc8e295bb4ee767d0",
        0.7029602086517478,
        0.6906010310919802,
    ],
    512: [
        "0a0cef6937719838f006b1393cda8a1b2ca64c171662d171f16ab17f6f809438",
        0.768430800805937,
        0.7599786793497202,
    ],
}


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


def hit(d):
    return 0.5 + 0.5 * np.where(abs(d) > 1e-10, np.sign(d), 0.0)


def date_margin(s):
    return (s[:, 0, 0] + s[:, 1, 1]) - (s[:, 0, 1] + s[:, 1, 0])


def matrices(u, v):
    w = v[:, ::-1, ::-1]
    x, y = date_margin(u * v), date_margin(u * w)
    analytic = (u[:, 0, 0] - u[:, 1, 1]) * (v[:, 0, 0] - v[:, 1, 1]) - (
        u[:, 0, 1] - u[:, 1, 0]
    ) * (v[:, 0, 1] - v[:, 1, 0])
    check(np.max(np.abs(x - y - analytic)) < 1.0e-12)
    check(np.max(np.abs(date_margin(u + v) - date_margin(u + w))) < 1.0e-12)
    i, j = hit(x), hit(y)
    return dict(
        natural=i,
        swapped=j,
        gain=i - j,
        lost=np.maximum(i - j, 0),
        recovered=np.maximum(j - i, 0),
        unchanged=(i == j).astype(float),
        larger_margin=hit(x - y),
        additive=hit(date_margin(u + v)),
    )


def simultaneous(x):
    h = odd(x.reshape(len(x), 2, 2, 8, -1, 4))
    uv = np.einsum("btij,buij->btui", h[:, 0], h[:, 1])
    vals = matrices(uv[..., :4].mean(-1), uv[..., 4:].mean(-1))
    moves = unit(x[..., 3] - np.concatenate((x[..., :1, 0], x[..., :-1, 3]), -1))
    earlier, later = np.split(moves, 2, -1)
    first = earlier[:, 0] @ earlier[:, 1].swapaxes(1, 2)
    last = later[:, 0] @ later[:, 1].swapaxes(1, 2)
    m1, m2 = date_margin(first + last), date_margin(first + last[:, ::-1, ::-1])
    check(np.max(abs(m1 - m2)) < 1.0e-12)
    vals.update(move=hit(m1), move_swapped=hit(m2))
    return vals, quiet(x).all(axis=2).any(axis=1)


def paired(a):
    # record index [question, day, half, channel]. No row shared by the two halves.
    d = a[:, 0] - a[:, 1]
    return hit((d[:, 0] * d[:, 1]).sum(-1))


def ranks(y, rng):
    m = y.shape[-1]
    index = np.lexsort((rng.random(y.shape), y), axis=-1)
    levels = (np.arange(m) - (m - 1) / 2) / np.sqrt((m * m - 1) / 12)
    z = np.empty_like(y, dtype=np.float64)
    np.put_along_axis(z, index, np.broadcast_to(levels, z.shape), axis=-1)
    return z


def profile(z):
    return np.stack(
        [
            (z[..., k:] * z[..., :-k]).mean(-1) + 1 / (z.shape[-1] - 1)
            for k in [1, 2, 4, 8]
        ],
        -1,
    )


def perm(z, rng, size):
    shape = z.shape
    tmp = z.reshape(*shape[:-1], -1, size)
    indices = rng.random(tmp.shape[:-1]).argsort(-1)
    return np.take_along_axis(tmp, indices[..., None], axis=-2).reshape(shape)


def halves(x):
    o, c = x[..., 0], x[..., 3]
    return c - np.concatenate((o[..., :1], c[..., :-1]), -1)


def adjacent(x, rng):
    # [question, day, half, minute, price]
    x = x.reshape(len(x), 2, 2, -1, 4)
    ch = halves(x)
    width = x[..., 1] - x[..., 2]
    gap = x[..., 1:, 0] - x[..., :-1, 3]
    scale = np.sqrt((width**2).sum(-1) + (gap**2).sum(-1))
    vals = dict(
        scale=paired(scale[..., None]),
        trend=paired(ch.sum(-1, keepdims=True)),
        move=paired(unit(ch)),
    )
    control = {k: np.zeros(len(x)) for k in ["order", "permute", "four", "magnitude"]}
    for i in range(16):
        z = ranks(ch, rng)
        for key, series in [
            ("order", z),
            ("permute", perm(z, rng, 1)),
            ("four", perm(z, rng, 4)),
            ("magnitude", ranks(abs(ch), rng)),
        ]:
            control[key] += paired(profile(series)) / 16
    vals.update(control)
    return vals, quiet(x[:, :, 0]).all(-1)


def unique_records(rows):
    return sorted(
        {
            (block, prod, i, j)
            for block, p, q, a, b, c, d in rows
            for prod, i, j in [(p, a, b), (q, c, d)]
        }
    )


def screen(tape, rows, n, disjoint):
    if disjoint:
        rows = unique_records(rows)
        t, p, *cols = zip(*rows)
        q = p
        starts = np.asarray(cols).T
    else:
        t, p, q, *cols = zip(*rows)
        starts = np.asarray(cols).T.reshape(-1, 2, 2)
    t, p, q = map(np.asarray, (t, p, q))
    batches = []
    rng = np.random.default_rng(19601 + n)
    for i in range(0, len(rows), 256):
        x = tape[starts[i : i + 256, ..., None] + np.arange(n), 1:]
        check((x > 0).all())
        prices = np.log(x.astype(float)) * 10000
        batches.append(adjacent(prices, rng) if disjoint else simultaneous(prices))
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

        if disjoint:
            gains = {
                k: interval(metrics["order"] - r)
                for k, r in [
                    ("chance", 0.5),
                    ("permute", metrics["permute"]),
                    ("four", metrics["four"]),
                    ("magnitude", metrics["magnitude"]),
                ]
            }
        else:
            gains = {"excess": interval(metrics["gain"])}
        return dict(
            n=int(flag.sum()),
            products=ps.tolist(),
            blocks=b.tolist(),
            counts=cnt.tolist(),
            effective=eff,
            eligible=bool(support),
            gains=gains,
            scores={k: float(v[flag].mean()) for k, v in metrics.items()},
            passed=bool(support and all(v["passed"] for v in gains.values())),
        )

    return dict(
        schedule=digest(rows),
        all=stats(np.ones(len(rows), bool)),
        quiet=stats(quiet_case),
    )


def main(folder):
    code = verify()
    tape, _, _ = market(folder)
    runs = {"synchronized": {}, "adjacent": {}}
    for n in LENGTHS:
        rows = addresses(folder, tape, n)
        check(digest(rows) == PREVIOUS[n][0])
        for k in runs:
            report = screen(tape, rows, n, k == "adjacent")
            if k == "synchronized":
                for label, h in zip(["all", "quiet"], PREVIOUS[n][1:]):
                    check(abs(report[label]["scores"]["natural"] - h) < 1e-12)
            runs[k][n] = report
            print(k, n, report["all"]["scores"], report["quiet"]["scores"], flush=True)
    ok = {
        k: [n for n, r in val.items() if r["all"]["passed"] and r["quiet"]["passed"]]
        for k, val in runs.items()
    }
    return dict(
        release=code,
        train_only=True,
        local_real_network=False,
        alpha=ALPHA,
        tests=runs,
        eligible_lengths=ok,
        passed={k: bool(len(v) >= 2 and 512 in v) for k, v in ok.items()},
    )


if __name__ == "__main__":
    with Path(sys.argv[2]).open("x") as f:
        json.dump(main(Path(sys.argv[1])), f, indent=2, allow_nan=False)
        f.write("\n")
