"""Arithmetic witness only; no encoder parameters, learning or scoring networks."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from checks import ROOT, seal
from order import arms, crossed, fact, unit, visit
from panels import windows

TRAIN = (64, 128, 512)
TEST = (96, 192, 384)
ALL = tuple(sorted(TRAIN + TEST))


def phases(x, n, temporal):
    first = x[:, :-n]
    a, b = x[:, -n : -n // 2], x[:, -n // 2 :]

    def turn(z):
        begin, end = z[:, :1, :1], z[:, -1:, 3:]
        if temporal:
            return begin + (z[:, ::-1, [3, 1, 2, 0]] - end)
        return begin + (end - z[:, ::-1, [3, 2, 1, 0]])

    A, B = turn(a), turn(b)
    shift = A[:, -1:, 3:] - a[:, -1:, 3:]
    return [
        np.concatenate([first, l, r], axis=1)
        for l, r in [(a, b), (a, B), (A, b + shift), (A, B + shift)]
    ]


def delta(y):
    return ((y[0] - y[1]) - (y[2] - y[3])) / 4


def reduce(x):
    m = x.shape[-1]
    groups = np.array_split(np.arange(m), min(m, 13))
    return np.add.reduceat(x, [g[0] for g in groups], axis=-1) / np.sqrt(
        [len(g) for g in groups]
    )


def basis(x, n, task, compact=True):
    v = x[:, -n:].reshape(len(x), 2, n // 2, 4)
    if task == "nested":
        times = visit((v[..., 0] + v[..., 3]) / 2)
        diff = times[..., ::-1] - times
        width = n // 4
        u = (np.cumsum(diff[..., :width], axis=-1) / np.arange(1, width + 1))[..., 1:]
    else:
        v = v.mean(-1)
        v = v - v.mean(-1, keepdims=True)
        u = v + v[..., ::-1] if task == "bow" else v - v[..., ::-1]
    u = unit(u)
    return reduce(u) if compact else u


def score(a, b):
    return ((a * b).sum(-1)).prod(-1)


def canonical(x):
    # Subtract the origin before changing views to avoid spurious tie-breaking.
    return x - x[:, :1, :1]


def embed(x):
    assert 0 < len(x[0]) <= 512
    v = [
        np.pad(canonical(x), ((0, 0), (512 - x.shape[1], 0), (0, 0))).reshape(
            len(x), -1
        )
    ]
    for n in ALL:
        for task in ["bow", "nested"]:
            if n <= x.shape[1]:
                a, b = basis(x, n, task).transpose(1, 0, 2)
                u = (a[:, :, None] * b[:, None, :]).reshape(len(x), -1)
            else:
                u = np.zeros((len(x), 169))
            v.append(u)
    z = np.concatenate(v, axis=-1)
    assert z.shape[1] == 4076
    return z


def logs(k):
    rng = np.random.default_rng(k)
    gap = rng.integers(-3, 4, (256, 512))
    body = rng.integers(-8, 9, gap.shape)
    c = (gap + body).cumsum(-1)
    o = c - body
    h = np.maximum(o, c) + rng.integers(0, 4, c.shape)
    l = np.minimum(o, c) - rng.integers(0, 4, c.shape)
    return np.stack([o, h, l, c], axis=-1).astype(float)


def check():
    x, y = logs(87291), logs(87292)
    mismatch = {}
    for task in ["old", "nested"]:
        a, b = basis(x, 128, task, False), basis(y, 64, task, False)
        left = delta(
            [score(a, basis(v, 128, task, False)) for v in phases(y, 64, True)]
        )
        right = delta(
            [score(b, basis(v, 64, task, False)) for v in phases(x, 128, True)]
        )
        mismatch[task] = dict(
            left_max=float(abs(left).max()),
            right_max=float(abs(right).max()),
            incompatible=int(((abs(left) > 1e-8) & (abs(right) < 1e-12)).sum()),
        )
    sx = x[:12]
    sy = y[:12]
    z = embed(sy)
    tests = []
    for j, n in enumerate(ALL):
        for task in ("bow", "nested"):
            q = phases(sx, n, task == "nested")
            terms = [embed(v[:, -n:]) for v in q]
            errors = [
                abs(
                    c[:, :2048].reshape(len(c), 512, 4)[:, -n:]
                    + v[:, -n : -n + 1, :1]
                    - v[:, -n:]
                ).max()
                for c, v in zip(terms, q, strict=True)
            ]
            d = delta(terms)
            if j:
                d -= delta([embed(v[:, -ALL[j - 1] :]) for v in q])
            target = score(basis(sx, n, task), basis(sy, n, task))
            e = abs((d * z).sum(1) - target).max()
            assert (
                e <= 1e-8 and max(errors) <= 1e-10 and abs(d[:, :2048]).max() <= 1e-10
            )
            tests.append(dict(n=n, task=task, error=e, price=max(errors)))
    return dict(mismatch=mismatch, tests=tests)


def contributions(x, y, n):
    # Paired independent queries and candidates, sum dot products block by block.
    x = canonical(x)
    y = canonical(y)
    views = phases(x, n, True)
    scores = np.zeros((len(ALL), len(x)))
    for j, m in enumerate(ALL):
        # Blocks that are contained in the rear half cannot respond to both flips.
        if m <= n // 2:
            continue
        for task in ("bow", "nested"):
            other = basis(y, m, task)
            scores[j] += delta([score(basis(v, m, task), other) for v in views])
    k = ALL.index(n)
    proj = score(basis(x, n, "nested"), basis(y, n, "nested"))
    err = abs(scores[k] - proj).max()
    assert err < 1e-8, (n, err)
    return dict(
        unprojected=score(basis(x, n, "nested", False), basis(y, n, "nested", False)),
        full=scores.sum(0),
        crop=scores[: k + 1].sum(0),
        difference=scores[k],
        trained_scales=scores[[ALL.index(v) for v in TRAIN]].sum(0),
    ), err


def evaluate(data, seed, refs):
    x = data["log"]
    stats = []
    for k, n in enumerate(TEST):
        _, code = arms(x, n)
        y = fact(x, n)
        ids = crossed(code, y, seed + n, data["calendar"])
        assert hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest() == refs[k]
        Q = ids[:, :2].ravel()
        rows = {}
        high = 0
        for pick in [2, 3]:
            C = np.repeat(ids[:, pick], 2)
            v, error = contributions(x[Q], x[C], n)
            high = max(high, error)
            for key, val in v.items():
                rows[key] = rows.get(key, 0) + val * (1 if pick == 2 else -1)
        truth = y[Q] * np.repeat(y[ids[:, 2]], 2)
        record = dict(n=n, pairs=len(ids), error=high, measures={})
        for key, t in rows.items():
            hit = ((1 + np.sign(t * truth)) / 2).reshape(-1, 2)
            record["measures"][key] = dict(
                single=hit.mean(),
                both=(hit == 1).all(1).mean(),
                ties=(hit == 0.5).mean(),
            )
        stats.append(record)
        print(seed, n, len(ids), flush=True)
    avg = {
        k: {
            field: np.mean([s["measures"][k][field] for s in stats])
            for field in ("both", "single")
        }
        for k in rows
    }
    a, b = avg["difference"], avg["unprojected"]
    return dict(
        by_span=stats,
        avg=avg,
        projection_ok=bool(all(a[field] >= b[field] - 0.02 for field in a)),
        full_loses=bool(a["single"] - avg["full"]["single"] >= 0.02),
        crop_near=bool(a["single"] - avg["crop"]["single"] <= 0.02),
    )


if __name__ == "__main__":
    r = {"release": seal(), "certificate": check()}
    ids = json.loads((ROOT / "configs/addresses.json").read_text())
    _, data = windows(Path(sys.argv[1]))
    for idx, group in enumerate(("early", "late")):
        r[group] = evaluate(data[idx], 28900 + idx * 1000, ids[group])
    with (ROOT / "runs/results.json").open("x") as f:
        json.dump(r, f, indent=2, allow_nan=False)
