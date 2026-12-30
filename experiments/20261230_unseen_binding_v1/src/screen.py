"""One pass on the locked training table. No weight, reader, chart or training access."""

from pathlib import Path
from collections import Counter, defaultdict
from typing import NamedTuple
import csv
import gzip
import hashlib
import json
import sys

import numpy as np

HOME = Path(__file__).resolve().parents[1]
SCALES = (16, 64, 128, 256, 512)


def must(cond, name):
    if not cond:
        raise ValueError(name)


def filehash(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def verify(base, manifest):
    for name, h in manifest.items():
        must(filehash(base / name) == h, name)


def facts(x):
    # Exact integers determine all three derived decimal fields as well.
    result = []
    for n in SCALES:
        a = x[512 - n :, 1:]
        h, low = a[:, 1], a[:, 2]
        ih = np.flatnonzero(h == h.max()) + 513 - n
        il = np.flatnonzero(low == low.min()) + 513 - n
        result.append(
            tuple(
                map(
                    int,
                    (
                        n,
                        a[0, 0],
                        a[-1, 3],
                        h.max(),
                        low.min(),
                        ih[0],
                        ih[-1],
                        len(ih),
                        il[0],
                        il[-1],
                        len(il),
                        h[n // 2 :].max() > h[: n // 2].max(),
                        low[n // 2 :].min() < low[: n // 2].min(),
                    ),
                )
            )
        )
    return tuple(result)


def stored(folder):
    result = defaultdict(list)
    with gzip.open(folder / "facts.csv.gz", "rt") as fp:
        rows = csv.reader(fp)
        keys = next(rows)
        must(
            keys[12:15] == ["net_log_bp", "range_log_bp", "close_frac"]
            and len(keys) == 17,
            "columns",
        )
        for row in rows:
            r = tuple(map(int, row[1:12] + row[15:]))
            _, a, b, h, low = r[:5]
            derived = np.round(
                [
                    1e4 * np.log(b / a),
                    1e4 * np.log(h / low),
                    (b - low) / (h - low) if h != low else -1.0,
                ],
                6,
            )
            must(
                np.array_equal(derived, list(map(float, row[12:15]))), "derived columns"
            )
            result[row[0]].append(r)
    must(
        len(result) == 40478
        and all(tuple(i[0] for i in a) == SCALES for a in result.values()),
        "five rows",
    )
    return {k: tuple(v) for k, v in result.items()}


class Visit(NamedTuple):
    j: int
    w: int
    high: int
    low: int
    high_leg: int
    mean_sign: int
    close_ranges: tuple


def sign(x):
    return int(np.sign(x))


def visit(x, j, w, period=1):
    cuts = np.array([j, j + w, j + 2 * w])
    must(j >= 1 and j + 2 * w < len(x), "bounds")
    must(np.all(np.diff(x[j - 1 : j + 2 * w + 1, 0]) == period), "time")
    must(
        np.all(x[cuts - 1, 4] == x[j - 1, 4]) and np.all(x[cuts, 1] == x[j - 1, 4]),
        "joint",
    )
    a, b = x[j : j + 2 * w].reshape(2, w, 5)
    d = sign(a[:, 2].max() - b[:, 2].max())
    if d == 0 or d != sign(a[:, 3].min() - b[:, 3].min()):
        return None
    ranges = tuple((int(u[:, 4].min()), int(u[:, 4].max())) for u in (a, b))
    return Visit(
        j,
        w,
        int(max(a[:, 2].max(), b[:, 2].max())),
        int(min(a[:, 3].min(), b[:, 3].min())),
        d,
        sign(a[:, 4].sum() - b[:, 4].sum()),
        ranges,
    )


def swap(x, v):
    y = x.copy()
    j, w = v.j, v.w
    y[j : j + w, 1:] = x[j + w : j + 2 * w, 1:]
    y[j + w : j + 2 * w, 1:] = x[j : j + w, 1:]
    return y


def locations(x):
    t, o, h, low, c = x.T
    bad = (h == h.max()) | (low == low.min())
    bad[256:] |= (h[256:] == h[256:].max()) | (low[256:] == low[256:].min())
    prefix = np.r_[0, np.cumsum(bad)]
    first, last = [], []
    ix = np.arange(1, 385)
    cuts = o[ix] == c[ix - 1]
    for w in (4, 8, 16, 32):
        j = ix[: -2 * w]
        end = j + 2 * w
        ok = ((end <= 256) | (j >= 256)) & (prefix[end] == prefix[j])
        ok &= cuts[: -2 * w] & cuts[w:-w] & cuts[2 * w :]
        ok &= (
            (c[j - 1] == c[j + w - 1])
            & (c[j - 1] == c[end - 1])
            & (t[end] - t[j - 1] == 2 * w + 1)
        )
        for k in j[ok].tolist():
            v = visit(x, k, w)
            if v is not None:
                (first if k < 256 else last).append(v)
    return first, last


def touch(a, b):
    # +1 means the first late leg touches only the earlier upper boundary.
    sides = []
    for low, high in b.close_ranges:
        up = high >= a.high
        down = low <= a.low
        if up == down:
            return 0
        sides.append(1 if up else -1)
    return sides[0] if sides[0] != sides[1] else 0


def choose(first, last):
    for a in first:
        for b in last:
            if touch(a, b):
                return a, b
    return first[0], last[0]


def verify_four(x, a, b, expected):
    vals = []
    for i, j in ((0, 0), (1, 0), (0, 1), (1, 1)):
        y = swap(x, a) if i else x
        y = swap(y, b) if j else y
        must(
            np.array_equal(x[-128:], y[-128:]) and np.array_equal(x[:, 0], y[:, 0]),
            "tail/time",
        )
        must(facts(y) == expected, "fact leakage")
        aa = visit(y, a.j, a.w)
        bb = visit(y, b.j, b.w)
        must(
            aa.high_leg == a.high_leg * (-1) ** i
            and bb.high_leg == b.high_leg * (-1) ** j,
            "order",
        )
        vals.append(
            [
                aa.high_leg * bb.high_leg,
                aa.high_leg * touch(aa, bb),
                aa.mean_sign * bb.mean_sign,
            ]
        )
    v = np.asarray(vals)
    must(np.array_equal(v, np.array([1, -1, -1, 1])[:, None] * v[0]), "interaction")
    return vals[0]


def support(rows):
    n = len(rows)
    prod = len({r[0] for r in rows})
    blocks = Counter(r[1] // (28 * 1440) for r in rows)
    eff = n * n / sum(k * k for k in blocks.values()) if n else 0.0
    win = sum(y == p for _, _, y, p in rows)
    tie = sum(p == 0 for _, _, _, p in rows)
    missed = n - win - tie
    coverage = n >= 1000 and prod >= 12 and eff >= 16
    return dict(
        families=n,
        original_positive=sum(y == 1 for _, _, y, _ in rows),
        products=prod,
        blocks=len(blocks),
        effective_blocks=eff,
        mean_correct=win,
        mean_wrong=missed,
        mean_tie=tie,
        mean_score=(win + 0.5 * tie) / n if n else None,
        coverage=coverage,
        local_candidate=coverage and missed >= 100,
    )


def run(market, folder):
    verify(HOME, json.loads((HOME / "release.json").read_text())["files"])
    verify(
        market,
        {
            k: v["sha256"]
            for k, v in json.loads((HOME / "configs/tape.json").read_text())[
                "files"
            ].items()
        },
    )
    files = json.loads((HOME / "configs/annotation.json").read_text())["files"]
    verify(
        folder,
        {
            k: files[k]
            for k in ("exchange.csv", "windows.csv", "index.json", "facts.csv.gz")
        },
    )
    tape = np.memmap(market / "bars.i8", mode="r", dtype="<i8").reshape(-1, 5)
    chart = set(json.loads((folder / "index.json").read_text())["pool"])
    with (folder / "exchange.csv").open() as f:
        old = {r["id"]: r for r in csv.DictReader(f)}
    reference = stored(folder)
    before, stable, totals = Counter(), Counter(), Counter()
    data = defaultdict(list)
    ledger = hashlib.sha256()
    with (folder / "windows.csv").open() as f:
        for r in csv.DictReader(f):
            key = r["id"]
            phase = r["phase"]
            n = int(r["minutes"])
            start = int(r["start_row"])
            x = tape[start : start + 512]
            must(
                len(x) == 512
                and int(r["first"]) == x[0, 0]
                and int(r["last"]) == x[-1, 0]
                and np.all(np.diff(x[:, 0]) > 0),
                "time grid",
            )
            orig = reference.pop(key)
            must(orig == facts(x), "original")
            if key in old:
                src = old.pop(key)
                j = int(src["first"]) - 1
                w = int(src["middle_end"]) - j
                v = visit(x, j, w, n)
                must(
                    v
                    and j + 2 * w == int(src["last"]) <= 448
                    and v.high_leg == 2 * int(src["high_first"]) - 1,
                    "old visit",
                )
                y = swap(x, v)
                u = visit(y, j, w, n)
                must(
                    u.high_leg == -v.high_leg and np.array_equal(x[-64:], y[-64:]),
                    "swap",
                )
                label = f"{phase}_{n}"
                before[label] += 1
                stable[label] += int(facts(y) == orig)
            if phase == "cross" or n != 1 or key in chart:
                continue
            totals[phase] += 1
            first, last = locations(x)
            if not first or not last:
                continue
            a, b = choose(first, last)
            order, hit, simple = verify_four(x, a, b, orig)
            ledger.update(
                json.dumps([key, a.j, a.w, b.j, b.w, order, hit, simple]).encode()
                + b"\n"
            )
            for name, target in (("order", order), ("boundary", hit)):
                if target:
                    data[name, phase].append(
                        (r["product"], int(r["last"]), target, simple)
                    )
    must(
        not old
        and not reference
        and sum(before.values()) == 17867
        and totals == {"early": 23012, "later": 9901},
        "coverage",
    )
    scores = {
        name: {p: support(data[name, p]) for p in ("early", "later")}
        for name in ("order", "boundary")
    }
    return dict(
        release=filehash(HOME / "release.json"),
        prior=dict(n=dict(before), identical=dict(stable)),
        eligible=dict(totals),
        scores=scores,
        candidate={
            name: all(s["local_candidate"] for s in v.values())
            for name, v in scores.items()
        },
        address_result_digest=ledger.hexdigest(),
        model_execution=False,
    )


if __name__ == "__main__":
    a, b, out = map(Path, sys.argv[1:])
    must(not out.exists(), "existing output")
    answer = run(a, b)
    with out.open("x") as f:
        json.dump(answer, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(answer))
