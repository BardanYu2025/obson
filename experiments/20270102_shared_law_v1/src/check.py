"""CPU price arithmetic. No real model, real weights, model search or learned reader."""

from pathlib import Path
import hashlib
import sys
import numpy as np
from base import ROOT, ensure, read, save, digest, sha
from frames import CUT, forbidden, parent_runs
from order import SCALES, ARMS, M, cut, laws, address, code, decode
from synthetic import blind, information
from observation import oracle_rank

COUNTS = {"later": 9901, "other": 2159}


def collect(tape, pack):
    a, groups, held = parent_runs(tape)
    intervals = forbidden(pack)
    panels = {key: [] for key in ("early", "later", "other")}
    for (p, c), by in sorted(groups.items()):
        for start, end in by[1]:
            for i in range(start, end - 511, 512):
                u = a[i : i + 512]
                left, right = u[0, 0], u[-1, 0]
                if any(left < r and right >= low for low, r in intervals[c]):
                    continue
                if left >= CUT:
                    key = "other" if p in held else "later"
                elif right < CUT and p not in held:
                    key = "early"
                else:
                    continue
                o, h, low, cl = u[:, 1:].T
                ensure(
                    (np.diff(u[:, 0]) > 0).all()
                    and (low > 0).all()
                    and (np.maximum(o, cl) <= h).all()
                    and (np.minimum(o, cl) >= low).all(),
                    "physical bars",
                )
                panels[key].append((p, c, i, u))
    for k, n in COUNTS.items():
        ensure(len(panels[k]) == n, k)
    return panels


SPAN = 28 * 1440


def samples(rows, width):
    parts = []
    cover = np.zeros(3, np.int64)
    for i in range(0, len(rows), 512):
        a = np.stack([u for _, _, _, u in rows[i : i + 512]])
        item = cut(a[:, :, 1:], a[:, :, 0], width)
        if item is None:
            continue
        ids, cand, y, count = item
        cover += count
        parts.append((ids + i, cand, y))
    ids, u, y = [np.concatenate(x) for x in zip(*parts)]
    ensure(cover[0] == len(y) + cover[1] + cover[2], "counts")
    return (
        ids,
        u,
        y,
        dict(
            eligible=int(len(y)),
            total=int(cover[0]),
            ties=int(cover[1]),
            nonpositive=int(cover[2]),
            used_windows=int(np.unique(ids).size),
        ),
    )


def stats(rows, ids):
    _, pr = np.unique([p for p, c, i, u in rows], return_inverse=True)
    _, tm = np.unique([u[-1, 0] // SPAN for p, c, i, u in rows], return_inverse=True)
    _, tm = np.unique(tm[ids], return_inverse=True)
    _, pr = np.unique(pr[ids], return_inverse=True)
    n = np.bincount(tm)
    m = len(n)
    k = int(pr.max() + 1)
    eff = float(n.sum() ** 2 / (n @ n))
    support = eff >= 16 and k >= 4 and len(ids) >= 500
    draw = np.random.default_rng(117).integers(0, m, size=(4096, m))
    den = n[draw].sum(1)

    def measure(vals):
        u = np.bincount(tm, weights=vals)
        v = np.bincount(pr, weights=vals)
        lo, hi = np.quantile(u[draw].sum(1) / den, [0.025, 0.975])
        good = int((u > 0).sum())
        pos = int((v > 0).sum())
        ok = (
            support
            and lo > 0
            and good * 2 > m
            and pos * 2 > k
            and vals.sum() > max(u.max(), v.max())
        )
        return dict(
            bits=float(vals.sum()),
            per_question=float(vals.mean()),
            interval=[float(lo), float(hi)],
            blocks=good,
            products=pos,
            stable=bool(ok),
        )

    return dict(blocks=m, effective=eff, products=k, support=bool(support)), measure


def contrasts():
    yield "fair", "pair"
    yield "pair", "activity"
    yield "activity", "base"
    yield "fair", "base"
    for k in ("A", "D", "magnitudes", "pooled", "separate", "joint"):
        yield "base", k
    for k in ("A", "D", "magnitudes", "pooled", "separate", "swap", "fair"):
        yield k, "joint"


def panel(rows, width, book):
    ids, u, y, cov = samples(rows, width)
    meta, measure = stats(rows, ids)
    keys = address(u)
    reports = {}
    cost = {}
    for name in ARMS:
        b = book[name]
        p = b[keys[name]]
        f = np.where(y, p, M - p).astype(float)
        val = np.log2(M / f)
        cost[name] = val
        buf = code(y, p)
        actual = decode(buf, p)
        ensure(np.array_equal(actual, y), "bit replay")
        overhead = len(buf) * 8 - val.sum()
        ensure(abs(overhead) < 128, "normalization")
        reports[name] = dict(
            bits=float(val.sum()),
            bpp=float(val.mean()),
            correct=float(
                ((p > M // 2) == y)[p != M // 2].sum() + 0.5 * np.sum(p == M // 2)
            )
            / len(y),
            table_bytes=0 if name == "fair" else b.nbytes,
            stream_bytes=len(buf),
            receipt=hashlib.sha256(buf).hexdigest(),
        )
    paired = {}
    for a, c in contrasts():
        da = reports[a]
        dc = reports[c]
        item = measure(cost[a] - cost[c])
        item["stream_saving"] = da["stream_bytes"] - dc["stream_bytes"]
        item["net_bytes"] = (
            item["stream_saving"] + da["table_bytes"] - dc["table_bytes"]
        )
        paired[a + "__" + c] = item
    paired["gamma"] = measure(cost["A"] + cost["D"] - cost["base"] - cost["joint"])
    primary = all(
        v["stable"]
        for key, v in paired.items()
        if key.endswith("__joint") or key == "gamma"
    )
    return dict(
        **cov,
        **meta,
        results=reports,
        paired=paired,
        primary=primary,
        side_counts=[int((~y).sum()), int(y.sum())],
    )


def contrast_checks():
    # Crossed two-fragment information vs independent order. A then D and the reverse
    # induce different answers for a cyclic ternary rule, including abstentions.
    from order import level, normalize, visible

    out = {}
    for mode in ("transfer", "independent"):
        cases = []
        for first in (-1, 0, 1):
            for second in (-1, 0, 1):
                for coin in (0, 1):
                    toss = (
                        coin
                        if mode == "independent" or first == second
                        else int((first - second) % 3 == 1)
                    )
                    line = [first, second, 0] + ([1, -1] if toss else [-1, 1])
                    cases.append([[0, max(0, v), min(0, v), v] for v in line])
        y = np.array(cases, dtype=np.int64).reshape(-1, 5, 1, 4)
        ensure((level(y, np.full(len(y), 100)) > 0).all(), "construction")
        canon, truth, _ = normalize(y)
        x = visible(canon)
        freq = laws(np.repeat(x, 64, axis=0), np.repeat(truth, 64))
        addr = address(x)
        tests = {}
        for k, v in freq.items():
            pp = v[addr[k]]
            tests[k] = float(
                np.log2(M / np.where(truth, pp, M - pp).astype(float)).mean()
            )
        if mode == "transfer":
            ensure(
                tests["joint"] < 0.45
                and tests["swap"] > 1
                and min(tests[k] for k in ("base", "A", "D", "pooled", "separate"))
                > 0.999,
                "controlled alternative",
            )
        else:
            ensure(all(value == 1.0 for value in tests.values()), "controlled null")
        out[mode] = tests
    return out


def study(panels):
    out = dict(
        synthetic=[blind(s) for s in (871, 872)], examples=information(), scales={}
    )
    out["checks"] = contrast_checks()
    out["rank"] = {k: oracle_rank(panels[k]) for k in COUNTS}
    print("Verified rank panels", flush=True)
    for width in SCALES:
        _, u, y, info = samples(panels["early"], width)
        book = laws(u, y)
        metrics = dict(
            source=info,
            tables={
                k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in book.items()
            },
        )
        for key in COUNTS:
            metrics[key] = panel(panels[key], width, book)
            print("verified", width, key, metrics[key]["eligible"], flush=True)
        metrics["joint"] = all(metrics[key]["primary"] for key in COUNTS)
        metrics["base"] = all(
            metrics[key]["paired"]["activity__base"]["stable"]
            and metrics[key]["paired"]["fair__base"]["stable"]
            for key in COUNTS
        )
        out["scales"][str(width)] = metrics
    out["multiscale"] = all(d["joint"] for d in out["scales"].values())
    return out


def main(tape, pack, out):
    ensure(not out.exists(), "output exists")
    rel = ROOT / "release.json"
    for f, h in read(rel)["files"].items():
        ensure(sha(ROOT / f) == h, f)
    panels = collect(tape, pack)
    ids = {k: digest([[p, c, i] for p, c, i, v in rows]) for k, rows in panels.items()}
    ensure(ids == read(ROOT / "configs/addresses.json"), "address mismatch")
    result = dict(release=sha(rel), addresses=ids, **study(panels))
    save(out, result)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
