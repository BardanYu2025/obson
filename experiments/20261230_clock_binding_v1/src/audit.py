"""Audit the signal and its shortcuts without reading weights or fitting."""

from collections import Counter
from pathlib import Path
import sys
import numpy as np
from base import ROOT, ensure, read, save, sha, digest
from frames import frames
from order import check_versions, complexity, order


def coverage(rows):
    blocks = Counter(v[3] // 40320 for v in rows)
    sites = Counter((v[4], v[5]) for v in rows)
    n = len(rows)
    plus = sum(r[6] > 0 for r in rows)
    win = sum(r[6] == r[7] for r in rows)
    ties = sum(r[7] == 0 for r in rows)
    return dict(
        n=n,
        products=len({r[0] for r in rows}),
        contracts=len({r[1] for r in rows}),
        blocks=len(blocks),
        effective=n * n / sum(c * c for c in blocks.values()) if n else 0,
        positions=len(sites),
        same=plus,
        different=n - plus,
        simple_correct=win,
        simple_tie=ties,
        simple_wrong=n - win - ties,
        simple_score=(win + ties / 2) / n if n else None,
        max_site_uses=max(sites.values(), default=0),
        product_counts=dict(sorted(Counter(v[0] for v in rows).items())),
        identity=digest(rows),
    )


def scalar_test(five, fifteen, pair):
    v = order(five.reshape(32, 3, 4)) * (fifteen[:, 0] == fifteen[:, 3])
    i, j, sign, _ = pair
    # Deliberately forget the addresses of every loop.
    counts = []
    for a, b in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
        w = v.copy()
        w[i] *= a
        w[j] *= b
        counts.append(int(w.sum()) ** 2)
    ensure(counts[0] - counts[1] - counts[2] + counts[3] == 8 * sign, "count shortcut")
    left = v[:12]
    right = v[16:28]
    conflict = bool(
        (left.max() > 0 and left.min() < 0) or (right.max() > 0 and right.min() < 0)
    )
    return conflict


def response(v):
    return v[0] - v[1] - v[2] + v[3]


def algebra():
    # Each row is exactly additive in the two bits, but has a different length.
    c = np.array([[1.0, 1.0, 1.0], [1.0, 2.0, 1.0], [1.0, 1.0, 3.0], [1.0, 2.0, 3.0]])
    lengths = np.linalg.norm(c, axis=1, keepdims=True)
    common = response(c) / (np.mean(lengths**2) ** 0.5)
    leak = np.linalg.norm(response(c / lengths))
    ensure(np.linalg.norm(common) == 0 and leak > 0, "normalization shortcut")
    # Within-source views agree perfectly even if two histories use opposite directions.
    ref = np.array([1.0, -1.0, -1.0, 1.0])
    within = float(ref @ ref) / 4
    across = float(ref @ (-ref)) / 4
    # Four examples with the same counts but a different binding at slots 0 and 2.
    x = np.array([1, -1, 1, -1])
    y = np.array([1, -1, -1, 1])
    ensure(x.sum() == y.sum() and x[0] * x[2] != y[0] * y[2], "address")
    return dict(
        additive_common=float(np.linalg.norm(common)),
        additive_per_record=float(leak),
        within=within,
        across=across,
        indices=[0, 2],
        count_alias=[x.tolist(), y.tolist()],
    )


def run(tape, pool):
    for f, h in read(ROOT / "release.json")["files"].items():
        ensure(sha(ROOT / f) == h, f)
    parts = ("early", "later", "extra")
    flow = {k: Counter() for k in parts}
    totals = {k: Counter() for k in parts}
    cases = {k: [] for k in parts}
    examples = {}
    for key, p, c, offset, t, x, five, fifteen in frames(tape, pool, flow):
        hard = complexity(x)
        ex = []
        cnt, pair = check_versions(x, five, fifteen, ex)
        totals[key].update(cnt)
        totals[key]["complex"] += int(hard)
        if ex and key not in examples:
            examples[key] = dict(
                address=digest([p, c, offset]), slot=ex[0], order_1=ex[1], order_5=ex[2]
            )
        if pair is None:
            continue
        conflict = scalar_test(five, fifteen, pair)
        totals[key]["count_shortcut"] += 1
        totals[key]["multiple_pair_answers"] += int(conflict)
        cases[key].append([p, c, offset, t, *pair, hard])
    out = {}
    for k in parts:
        all_ = coverage(cases[k])
        sub = coverage([r for r in cases[k] if r[-1]])
        n, prod, wrong, complex_n = (
            (200, 5, 20, 40) if k == "extra" else (1000, 12, 100, 200)
        )
        passed = (
            all_["n"] >= n
            and all_["products"] >= prod
            and all_["effective"] >= 16
            and all_["simple_wrong"] >= wrong
            and sub["n"] >= complex_n
        )
        ensure(
            flow[k]["original"] == sum(flow[k].values()) - flow[k]["original"],
            "accounting",
        )
        ensure(
            totals[k]["visible"] + totals[k]["fine_only"] == totals[k]["fine"],
            "coverage",
        )
        out[k] = dict(
            flow=dict(flow[k]),
            support=dict(totals[k]),
            both=all_,
            complex=sub,
            coverage_ok=passed,
        )
        print(k, flow[k], totals[k], all_["n"], sub["n"], passed, flush=True)
    return dict(
        release=sha(ROOT / "release.json"),
        panels=out,
        examples=examples,
        algebra=algebra(),
    )


if __name__ == "__main__":
    ensure(len(sys.argv) == 4, "market archive, anonymous pack, fresh output")
    save(Path(sys.argv[3]), run(Path(sys.argv[1]), Path(sys.argv[2])))
