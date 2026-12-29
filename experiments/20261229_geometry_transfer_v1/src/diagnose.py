"""A reader-free instrument check. Never loads an encoder or uses development scores."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from checks import ROOT, seal
from panels import windows

WIDTHS = (8, 32, 128)
DAYBLOCK = 28 * 24 * 60
LEFT, RIGHT = np.triu_indices(8, 1)


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def bank(a, b):
    p, _, end = a["calendar"]
    q, start, now = b["calendar"]
    assert end.max() < start.min()
    blocks, group = np.unique(now // DAYBLOCK, return_inverse=True)
    by_time = np.unique(end // DAYBLOCK, return_inverse=True)[1] % len(blocks)
    pools = [[] for _ in blocks]
    for k in np.unique(end // DAYBLOCK):
        ids = np.flatnonzero(end // DAYBLOCK == k)
        for prod in np.unique(p[ids]):
            j = ids[p[ids] == prod]
            if len(j) >= 8:
                pools[by_time[j[0]]].append((prod, j))
    rng = np.random.default_rng(189)
    ids = []
    for prod, t in zip(q, group, strict=True):
        options = [x for other, x in pools[t] if other != prod]
        if not options:
            raise ValueError("No cross-product gallery")
        ids.append(rng.choice(options[rng.integers(len(options))], 8, replace=False))
    ids = np.stack(ids)
    assert (np.diff(np.sort(ids, axis=1), axis=1) > 0).all()
    assert (p[ids] != q[:, None]).all() and (p[ids] == p[ids[:, :1]]).all()
    assert ((end[ids] // DAYBLOCK) == (end[ids[:, :1]] // DAYBLOCK)).all()
    assert (by_time[ids] == group[:, None]).all()
    return ids, group


def rank(scores):
    d = scores[:, LEFT] - scores[:, RIGHT]
    assert np.isfinite(d).all()
    return np.where(abs(d) <= 1e-12, 0, np.sign(d)).astype("i1")


def unit(z):
    norm = np.linalg.norm(z, axis=1, keepdims=True)
    return z / np.where(norm == 0, 1, norm)


def match(x, ids, *, cosine):
    v = x.astype("f8").reshape(len(x), -1)
    if cosine:
        v = unit(v)
    u = v[-len(ids) :]
    score = []
    for j in range(0, len(ids), 128):
        a = ids[j : j + 128]
        q = u[j : j + 128, None]
        diff = v[a]
        score.append((diff * q).sum(-1) if cosine else -np.mean((diff - q) ** 2, -1))
    return np.concatenate(score)


def prices(log):
    # Commit price controls before judging a single pair.
    x = log - log[:, :1, :1]
    movement = x[:, :, 1] - x[:, :, 2]
    movement[:, 1:] += np.abs(x[:, 1:, 0] - x[:, :-1, 3])
    scale = movement.mean(1)
    x = (x / np.where(scale > 0, scale, 1)[:, None, None].astype("f4")).astype("f4")
    yield "price", x
    fields = x.copy()
    fields[:, :, 1:] -= x[:, :, :1]
    yield "fields", fields
    del fields
    yield "centered", x - x.mean(1, keepdims=True, dtype="f8")
    yield "steps", np.diff(x, axis=1, prepend=np.zeros_like(x[:, :1]))
    c = x[:, :, 3].astype("f8")
    yield (
        "summary",
        np.stack(
            [
                c[:, -1],
                x[:, :, 1].max(1),
                x[:, :, 2].min(1),
                c.mean(1),
                np.abs(np.diff(c, axis=1)).sum(1) / 512,
            ],
            1,
        ),
    )
    multi = []
    for w in WIDTHS:
        seg = c.reshape(len(c), -1, w)
        for y in [
            seg[:, :, w // 2 :].mean(2) - seg[:, :, : w // 2].mean(2),
            np.diff(seg.mean(2), axis=1),
        ]:
            multi.append(y / np.sqrt(y.shape[1]))
    yield "linear", np.concatenate(multi, axis=1)
    yield "activity", np.sqrt(np.maximum(movement, 0))


def ordinal(c, w):
    # Sum signs in bounded batches, without breaking quote ties.
    inner = []
    across = []
    for k in range(0, len(c), 128):
        b = c[k : k + 128].reshape(-1, 512 // w, w)
        a = b[:, :, :, None]
        d = b[:, :, None, :]
        sign = (a > d).astype("i1") - (a < d)
        inner.append(np.tril(sign, -1).sum((2, 3)) / (w * (w - 1) / 2))
        a = a[:, 1:]
        d = d[:, :-1]
        across.append(((a > d).sum((2, 3)) - (a < d).sum((2, 3))) / (w * w))
    return np.concatenate(inner), np.concatenate(across)


def facts(log):
    v = log[:, :, 1] - log[:, :, 2]
    v[:, 1:] += np.abs(log[:, 1:, 0] - log[:, :-1, 3])
    total = v.sum(1, keepdims=True)
    assert v.min() >= 0
    for w in WIDTHS:
        u = v.reshape(len(v), -1, w).sum(2)
        yield (
            f"activity{w}",
            np.sqrt(
                np.divide(
                    u, total, out=np.full_like(u, 1 / u.shape[1]), where=total > 0
                )
            ),
        )
        inner, across = ordinal(log[:, :, 3], w)
        yield f"within{w}", inner
        yield f"history{w}", across


def binary_check(tape, data):
    """Recompute the ideal binary coordinate on the exact archived address lists."""
    out = {}
    for name, periods in json.loads(
        (ROOT / "configs/matches.json").read_text()
    ).items():
        w = int(name[:-1])
        high = name[-1] == "H"
        side = 1 if high else -1
        rows = []
        for selected, part in zip(periods, data, strict=True):
            assert np.isin(selected, part["index"]).all() and len(set(selected)) == len(
                selected
            )
            n = len(selected) // 2
            q = tape[np.asarray(selected)[:, None] + np.arange(512 - w, 512), 1:]
            levels = []
            for half in np.split(q, 2, axis=1):
                field = side * half[:, :, 1 if high else 2]
                old = field[:, -8:].max(1)
                body = np.maximum(side * half[:, :-8, 0], side * half[:, :-8, 3])
                new = np.where(
                    body <= old[:, None], field[:, :-8], np.iinfo("i8").min
                ).max(1)
                assert (new > old).all()
                levels.append((old, new))
            gaps = np.stack([b - a for a in levels[0] for b in levels[1]])
            assert (gaps != 0).all()
            y = (gaps > 0).astype(int)
            response = y[1] - y[0] - y[3] + y[2]  # -mixed difference
            assert (abs(response[:n]) == 1).all() and not response[n:].any()
            assert (
                np.isin(y[:, :n].sum(0), [1, 3]).all()
                and np.isin(y[:, n:].sum(0), [0, 4]).all()
            )
            rows.append(
                dict(
                    n=n,
                    positive=int((response > 0).sum()),
                    negative=int((response < 0).sum()),
                    mean=float(response[:n].mean()),
                    mean_abs=float(abs(response[:n]).mean()),
                    null_abs=float(abs(response[n:]).mean()),
                )
            )
        out[name] = rows
    return out


def stats(group, prod):
    n = np.bincount(group)
    k = len(n)
    draws = np.random.default_rng(190).multinomial(k, np.full(k, 1 / k), 12000)
    wp = draws / (draws @ n)[:, None]
    _, i = np.unique(prod, return_inverse=True)
    counts = np.bincount(i)

    def summary(x):
        assert x.shape == (len(group),)
        totals = np.bincount(group, weights=x)
        loo = (totals.sum() - totals) / (len(x) - n)
        boots = wp @ totals
        return dict(
            mean=float(x.mean()),
            by_product=float((np.bincount(i, weights=x) / counts).mean()),
            omit_min=float(loo.min()),
            omit_max=float(loo.max()),
            q05=float(np.quantile(boots, 0.05)),
            q95=float(np.quantile(boots, 0.95)),
        )

    return summary


def screen(tape, data):
    a, b = data
    ids, group = bank(a, b)
    product = b["calendar"][0]
    n = np.bincount(group)
    logs = np.concatenate([a["log"], b["log"]])
    base = {}
    fingerprints = {}
    for name, x in prices(logs):
        s = match(x, ids, cosine=True)
        base[name] = rank(s)
        fingerprints[name] = digest(s)
        if name == "price":
            assert (rank(3 * s + 1) == base[name]).all()
    perm = np.random.default_rng(191).permuted(
        np.broadcast_to(np.arange(8), ids.shape), axis=1
    )
    base["permuted"] = rank(perm)
    out = dict(
        queries=len(ids),
        pairs=ids.size * 7 // 2,
        products=len(set(product)),
        blocks=len(n),
        effective=float(n.sum() ** 2 / (n @ n)),
        counts=n.tolist(),
        unique_gallery=len(np.unique(ids)),
        addresses=digest(a["index"][ids]),
        base=fingerprints,
    )
    summarise = stats(group, product)
    ref = base["price"]
    votes = []
    ideal = []
    cells = {}
    for name, x in facts(logs):
        y = rank(match(x, ids, cosine=False))
        votes.append(y)
        ideal.append(unit(np.column_stack([x, np.all(x == 0, axis=1)])))
        cells[name] = dict(
            available=float((y != 0).mean()),
            oracle=float(0.5 + 0.5 * abs(y).mean()),
            means={key: float(0.5 + 0.5 * (y * r).mean()) for key, r in base.items()},
        )
    out["cells"] = cells
    helper = rank(match(np.concatenate(ideal, axis=1), ids, cosine=True))
    for key, y in zip(cells, votes, strict=True):
        cells[key]["positive_check"] = float(0.5 + 0.5 * (helper * y).mean())
    target = np.mean(votes, axis=0)
    # One native retrieval order for every question. A majority oracle can
    # disagree across pairs and may not even be representable by a ranking.
    ceiling = 0.5 + 0.5 * abs(target)
    out["ceiling"] = summarise(ceiling.mean(1))
    out["conflict"] = float(((np.max(votes, 0) > 0) & (np.min(votes, 0) < 0)).mean())
    out["positive_check"] = summarise((0.5 + 0.5 * target * helper).mean(1))
    rows = {}
    for key, r in base.items():
        margin = 0.5 * target * (r - ref)
        up = float(np.maximum(margin, 0).mean())
        down = float(np.maximum(-margin, 0).mean())
        value = 0.5 + 0.5 * target * r
        assert (
            abs(float(margin.mean()) - (up - down)) < 1e-12
            and (value <= ceiling + 1e-12).all()
        )
        rows[key] = dict(
            positive_check_gain=summarise(
                (0.5 + 0.5 * target * helper - value).mean(1)
            ),
            score=summarise(value.mean(1)),
            changed=float((r != ref).mean()),
            pair_fixed_credit=up,
            pair_harmed_credit=down,
            delta=summarise(margin.mean(1)),
            headroom=summarise((ceiling - value).mean(1)),
        )
    out["summary"] = rows
    controls = [v for k, v in rows.items() if k not in ("price", "permuted")]
    out["passed"] = bool(
        out["effective"] >= 16
        and out["products"] >= 20
        and min(x["available"] for x in cells.values()) >= 0.5
        and min(v["positive_check_gain"]["q05"] for v in rows.values()) > 0
        and min(v["headroom"]["mean"] for v in rows.values()) >= 0.02
        and any(v["delta"]["q05"] > 0 or v["delta"]["q95"] < 0 for v in controls)
    )
    # First near-round-trip example in which the fixed filter changes a
    # history comparison. Illustration only, never used for sample selection.
    c = b["log"][:, :, 3]
    o = b["log"][:, 0, 0]
    near = abs(c[:, -1] - o) <= 0.10 * np.abs(
        np.diff(c, prepend=o[:, None], axis=1)
    ).sum(1)
    out["small_net"] = dict(
        n=int(near.sum()),
        scores={
            key: float(0.5 + 0.5 * (target[near] * r[near]).mean())
            for key, r in base.items()
        },
    )
    direction = np.sign(logs[:, -1, 3] - logs[:, 0, 0])
    same = direction[ids] == direction[-len(ids) :, None]
    shared = same[:, LEFT] & same[:, RIGHT] & near[:, None]
    by = shared.sum(1)
    # Equal weight to each supported query, even when few pairs survive.
    valid = by > 0
    out["same_direction_small_net"] = dict(
        queries=int(valid.sum()),
        pairs=int(shared.sum()),
        scores={
            key: float(
                0.5 + 0.5 * ((target * r * shared).sum(1)[valid] / by[valid]).mean()
            )
            for key, r in {**base, "positive_check": helper}.items()
        },
    )
    sel = np.argwhere(near[:, None] & (ref * base["linear"] == -1) & (votes[-1] != 0))
    if len(sel):
        q, t = sel[0]
        j, k = ids[q, [LEFT[t], RIGHT[t]]]

        def example(v, i):
            row = tape[v["index"][i] + np.arange(512), 1:]
            return dict(
                product=str(v["calendar"][0][i]),
                address=int(v["index"][i]),
                open=float(row[0, 0] / 1e4),
                close=float(row[-1, -1] / 1e4),
                history128=ordinal(row[None, :, -1], 128)[1][0].tolist(),
            )

        out["example"] = dict(
            query=example(b, q),
            left=example(a, j),
            right=example(a, k),
            price=int(ref[q, t]),
            linear=int(base["linear"][q, t]),
            vote=int(votes[-1][q, t]),
        )
    return out


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    release = seal()
    tape, data = windows(Path(sys.argv[1]))
    evidence = dict(
        release=release,
        counts=[len(v["index"]) for v in data],
        binary=binary_check(tape, data),
        natural=screen(tape, data),
    )
    with open(sys.argv[2], "x") as f:
        json.dump(evidence, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    print("Instrument checks", evidence["natural"]["passed"])


if __name__ == "__main__":
    main()
