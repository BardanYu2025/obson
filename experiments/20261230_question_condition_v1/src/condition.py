"""Chronology arithmetic, independent of real embeddings. No training or weight execution."""

from pathlib import Path
import sys
import numpy as np
from numerics import (
    ROOT,
    read,
    save,
    verify,
    ensure,
    sha,
    quiet,
    norm,
    score,
    EDGE_LEFT,
    EDGE_RIGHT,
    TOL,
)

BLOCK = 28 * 1440


def contacts(x, parity):
    # Skip first and last 2 bars of the early half and each late quarter to fix seams.
    refs = x[:, 2 + parity : 254 : 2, 3]
    late = x[:, 256:].reshape(len(x), 4, 64, 4)[:, :, 2 + parity : 62 : 2]
    p = refs[:, None, :, None]
    return (late[:, :, None, :, 2] <= p) & (p <= late[:, :, None, :, 1])


def agreement(m):
    # m[b,k,i,t]. Sum signed order of all hit pairs without forming a quadratic array of pairs.
    # Rows i'<i are inspected up to, but excluding, the current row.
    a = m.astype("i4")
    prev = np.cumsum(a, axis=2, dtype="i4") - a
    less = np.cumsum(prev, axis=3, dtype="i4") - prev
    greater = prev.sum(-1, dtype="i4", keepdims=True) - prev - less
    q = (a * (less - greater)).sum((2, 3), dtype="i8")
    return q / np.maximum(1, a.sum((2, 3)))


def pick(m, kind):
    if kind == "first":
        t = m.argmax(-1)
    elif kind == "last":
        t = m.shape[-1] - 1 - m[..., ::-1].argmax(-1)
    else:
        raise ValueError(kind)
    return (np.arange(m.shape[-1]) == t[..., None]) & m


def clock_covariance(m):
    i = np.linspace(-1.0, 1.0, m.shape[-2])[None, None, :, None]
    t = np.linspace(-1.0, 1.0, m.shape[-1])[None, None, None, :]

    def total(v):
        return np.sum(v, axis=(2, 3))

    cov = total(m * i * t) - total(m * i) * total(m * t) / np.maximum(total(m), 1)
    return norm(cov)


def two_draws(m):
    # Draw two DIFFERENT hits per early reference (or keep its only hit).
    # Conditional marginals of the earlier and later member of the unordered pair.
    n = m.sum(-1, keepdims=True, dtype=np.int32)
    before = m.cumsum(-1, dtype=np.int32) - m
    after = n - m - before
    return tuple(
        m * np.where(n == 1, 1.0, a / np.maximum(n * (n - 1) // 2, 1))
        for a in (after, before)
    )


def expected_order(a):
    past = a.cumsum(2) - a
    less = past.cumsum(3) - past
    s = (a * (2 * less + past - past.sum(3, keepdims=True))).sum((2, 3))
    count = (a.sum(3) > 0).sum(2)
    return np.where(abs(s) > 1e-9, s, 0) / np.maximum(count, 1)


def doubled(m):
    return np.concatenate([m[:, ::2], m[:, 1::2]], axis=3)


def features(x, wide):
    a, b = contacts(x, 0), contacts(x, 1)
    if wide:
        a, b = doubled(a), doubled(b)

    def extend(h):
        return norm(np.repeat(h, 2, axis=1)) if wide else norm(h)

    first, last = [extend(agreement(pick(a, k))) for k in ("first", "last")]
    out = dict(
        positive=norm(np.hstack([first, last])),
        order=extend(agreement(a)),
        counts=extend(a.sum((2, 3))),
        covariance=extend(clock_covariance(a)),
    )
    early, late = [extend(expected_order(p)) for p in two_draws(a)]
    out["sample"] = norm(np.hstack([early, late]))
    close = x[:, ::2, 3].astype(float)
    av = close.reshape(-1, 16, 16).mean(2)
    out["coarse"] = norm(av - av.mean(1, keepdims=True))
    raw = x[:, ::2].reshape(len(x), -1).astype(float)
    out["ohlc"] = norm(raw - raw.mean(1, keepdims=True))
    out["close"] = norm(close - close.mean(1, keepdims=True))
    out["odd"] = np.stack([score(first), score(last)], -1)
    out["pair_rule"] = np.stack([score(early), score(late)], -1)
    out["target"] = np.stack(
        [score(norm(agreement(pick(b, k)))) for k in ("first", "last")], -1
    )
    return out


def relations(x):
    x = x.reshape(-1, 3, 2, x.shape[-1])
    r = x[:, :, 0] - x[:, :, 1]
    return (
        r[:, EDGE_LEFT].reshape(-1, r.shape[-1]),
        r[:, EDGE_RIGHT].reshape(-1, r.shape[-1]),
    )


def examples(x, y):
    u, v = relations(x)
    f, last = y.reshape(-1, 2).T
    bank = []
    for labels in ((f + last) / 2, (f - last) / 2):
        mat = (u.T * labels) @ v
        mat = mat + mat.T
        bank.append(mat / max(1e-12, np.linalg.norm(mat)))
    return np.stack(bank)


def ask(x, bank):
    u, v = relations(x)
    a, b = [((u @ mat) * v).sum(1) for mat in bank]
    s = np.stack([a + b, a - b], 1).reshape(-1, 3, 2)
    return np.where(np.abs(s) > TOL, np.sign(s), 0)


def predictions(x, books):
    out = {k: ask(x[k], v) for k, v in books.items() if k not in ("wrong", "few")}
    out["few"] = ask(x["sample"], books["few"])
    out["wrong"] = ask(x["sample"], books["wrong"])
    out["swapped"] = out["sample"][..., ::-1]
    out["fixed"] = np.repeat(score(x["order"])[..., None], 2, -1)
    out["constant"] = np.zeros_like(out["fixed"])
    out["odd"] = x["odd"]
    out["pair_rule"] = x["pair_rule"]
    return out


CONTROLS = (
    "constant",
    "fixed",
    "wrong",
    "order",
    "counts",
    "covariance",
    "coarse",
    "ohlc",
    "close",
)


def assess(y, pred, days, seed, wide):
    # Draw whole time blocks, keeping the six-chart groups and three edges intact.
    days, idx = np.unique(days, return_inverse=True)
    w = np.random.default_rng(seed).multinomial(
        len(days), np.ones(len(days)) / len(days), size=20000
    )
    names = list(pred)
    pr = np.stack(list(pred.values()), axis=2)
    pts = 0.5 + 0.5 * pr * y[:, :, None, :]
    data = {}
    for k, mask in [
        ("all", np.ones(y.shape[:2], bool)),
        ("switch", y.prod(-1) < 0),
        ("same", y.prod(-1) > 0),
    ]:
        counts = np.bincount(idx, weights=mask.sum(1))
        den = w @ counts
        ensure(counts.sum() > 0 and (den > 0).all(), "insufficient support")
        v = pts.mean(-1) * mask[..., None]
        sums = np.zeros((len(days), len(names)))
        np.add.at(sums, idx, v.sum(1))
        r = (w @ sums) / den[:, None]
        ref = r[:, [names.index(a) for a in CONTROLS]].max(1)
        mark = r[:, names.index("sample")]
        # Two targets each on three panels, two spans, three scopes.
        lo = np.quantile(np.column_stack([mark - 0.5, mark - ref]), 0.05 / 36, axis=0)
        best = max(
            float(v[:, :, names.index(a)].sum() / counts.sum()) for a in CONTROLS
        )
        stats = {}
        for a, i in zip(names, range(len(names))):
            t = pred[a][mask]
            stats[a] = dict(
                mean=float(pts[:, :, i, :][mask].mean()),
                by_question=pts[:, :, i, :][mask].mean(0).tolist(),
                both=float(((t * y[mask]) > 0).all(1).mean()),
                changed=float((t.prod(1) < 0).mean()),
                abstain=float((t == 0).mean()),
            )
        val = stats["sample"]["mean"]
        eff = float(counts.sum() ** 2 / (counts @ counts))
        ok = (
            eff >= 16
            and counts.sum() >= 120
            and val >= (0.55 if k == "switch" or wide else 0.60)
            and lo[0] > 0
        )
        if k == "switch":
            ok = (
                ok and lo[1] > 0 and val - best >= 0.03 and stats["few"]["mean"] >= 0.53
            )
        if k == "all":
            ok = ok and min(stats["sample"]["by_question"]) >= (0.55 if wide else 0.60)
        if k == "same":
            ok = ok and val >= stats["fixed"]["mean"] - 0.03
        data[k] = dict(
            n=int(counts.sum()),
            actual_blocks=int((counts > 0).sum()),
            effective=eff,
            lower=lo.tolist(),
            max_control=best,
            metrics=stats,
            passed=bool(ok),
        )
    data["single_limit"] = float(0.5 + np.abs(y.sum(-1)).mean() / 4)
    data["both_pass"] = all(data[k]["passed"] for k in ("all", "switch", "same"))
    return data


def flatten(groups):
    return [r for g in groups for p in g for r in p]


def run(market, folder, out):
    release = verify()
    ensure(np.__version__ == "2.3.3", "environment")
    for f, h in read(ROOT / "configs/groups.json")["files"].items():
        ensure(sha(folder / f) == h, f)
    file = market / "bars.i8"
    ensure(
        sha(file) == read(ROOT / "configs/tape.json")["files"]["bars.i8"]["sha256"],
        "quotes",
    )
    tape = np.memmap(file, mode="r", dtype="<i8").reshape(-1, 5)
    reserved = [r[2] for r in flatten(read(folder / "review-source.json"))]
    sets = {k: read(folder / (k + ".json")) for k in ("write", "read", "transfer")}
    rows = {k: flatten(g) for k, g in sets.items()}
    ensure(
        max(r[4] for r in rows["write"])
        < min(r[3] for k in ("read", "transfer") for r in rows[k]),
        "time",
    )
    ensure(
        not {r[0] for r in rows["transfer"]}.intersection(
            r[0] for k in ("write", "read") for r in rows[k]
        ),
        "product",
    )
    ensure(
        np.min(np.diff(sorted(reserved + [r[2] for a in rows.values() for r in a])))
        >= 512,
        "overlap",
    )
    out.mkdir(exist_ok=False, parents=True)
    records = {}
    for j, (key, groups) in enumerate(sets.items()):
        ids = np.array([r[2] for r in rows[key]])
        ensure(
            np.array_equal(tape[ids, 0], [r[3] for r in rows[key]])
            and np.array_equal(tape[ids + 511, 0], [r[4] for r in rows[key]]),
            "endpoints",
        )
        dates = np.array([g[0][0][-1] // BLOCK for g in groups])
        low = []
        for wide in [False] if key == "write" else [False, True]:
            parts = []
            for t in range(0, len(ids), 96):
                x = tape[ids[t : t + 96, None] + np.arange(512), 1:]
                if not wide:
                    low.extend(quiet(x))
                parts.append(features(x, wide))
            h = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
            ensure(all(np.isfinite(v).all() for v in h.values()), "numeric")
            if key == "write":
                books = {
                    k: examples(h[k], h["odd"])
                    for k in (
                        "sample",
                        "positive",
                        "order",
                        "counts",
                        "covariance",
                        "ohlc",
                        "close",
                        "coarse",
                    )
                }
                books["wrong"] = examples(h["sample"], np.roll(h["odd"], 1, axis=0))
                choose = np.random.default_rng(20401).choice(
                    len(groups), 128, replace=False
                )
                # 128 distinct source groups, one question each, with no label screening.
                edge = np.random.default_rng(20402).integers(0, 3, 128)
                subset = np.zeros_like(h["odd"])
                subset[choose, edge] = h["odd"][choose, edge]
                books["few"] = examples(h["sample"], subset)
                bank_index = {k: float((a[0] * a[1]).sum()) for k, a in books.items()}
                print("Reference examples", len(groups) * 3, flush=True)
                continue
            p = predictions(h, books)
            tag = "128" if wide else "64"
            save(
                out / (key + tag + ".json"),
                {
                    k: v.astype("i1").tolist()
                    for k, v in dict(p, target=h["target"]).items()
                },
            )
            for label, mask in [
                (key, np.ones(len(groups), bool)),
                ("quiet", np.array(low).reshape(-1, 6).sum(1) >= 3),
            ]:
                if label == "quiet" and key != "read":
                    continue
                ensure(
                    mask.sum() == {"read": 1371, "transfer": 284, "quiet": 205}[label],
                    "stratum",
                )
                r = assess(
                    h["target"][mask],
                    {k: v[mask] for k, v in p.items()},
                    dates[mask],
                    20400 + (3 if label == "quiet" else j),
                    wide,
                )
                r["within_odd"] = {
                    k: float(0.5 + 0.5 * np.mean(p[k][mask] * h["odd"][mask]))
                    for k in ("sample", "positive", "few", "fixed", "pair_rule")
                }
                r["blocks"] = int(len(np.unique(dates[mask])))
                records[label + tag] = r
                print(label, tag, r["both_pass"], flush=True)
    save(
        out / "study.json",
        dict(
            release=release,
            inner=bank_index,
            records=records,
            qualified=all(a["both_pass"] for a in records.values()),
        ),
    )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
