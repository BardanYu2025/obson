"""Count admissible changes. The scans do not fit models or score market outcomes."""
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .identity import CFG, ROOT, emit, read, sha, verify
from .witness import exact


def disjoint(values):
    # Maximum disjoint unequal pairs of highs in one (open,close,range) group.
    n = len(values)
    if n < 2:
        return 0
    return min(n // 2, n - max(Counter(values).values()))


def separated(left, right):
    if not left or not right:
        return 0
    m = max((Counter(left) + Counter(right)).values())
    return min(len(left), len(right), len(left) + len(right) - m)


def multiplicities(x):
    # Equal body prices AND equal range. A changed high changes the low as well.
    n = len(x)
    sizes, far = 0, 0
    groups = defaultdict(list)
    for i, (o, h, l, c) in enumerate(x.tolist()):
        assert 0 < l <= min(o, c) <= max(o, c) <= h
        groups[o, c, h - l].append((i, h))
    for members in groups.values():
        if len(members) < 2:
            continue
        all_h = [h for i, h in members]
        d = disjoint(all_h)
        if d:
            sizes += d
            left = [h for i, h in members if i < n // 4]
            right = [h for i, h in members if i >= n - n // 4]
            far += separated(left, right)
    assert 0 <= far <= sizes <= n // 2
    return sizes, far


def stats(counts):
    v = np.asarray(counts, dtype=np.int64)
    return dict(
        windows=len(counts),
        one_or_more=int((v >= 1).sum()),
        two_or_more=int((v >= 2).sum()),
        median=float(np.median(v)),
        maximum=int(v.max()),
        sum=int(v.sum()),
        unseen_after_one=int(np.maximum(v - 1, 0).sum()),
    )


def census(source):
    for f, ref in read(ROOT / "configs/tape.json").items():
        assert (source / f).stat().st_size == ref["bytes"]
        assert sha(source / f) == ref["sha256"]
    table = read(source / "runs.json")
    bars = np.memmap(source / "bars.i8", dtype="<i8", mode="r").reshape(-1, 5)
    n = CFG["n"]
    result = {}
    for period, expected in CFG["period_windows"].items():
        counts = []
        by = defaultdict(list)
        for product, contract, k, part, i, length in table:
            if part != "train" or k != int(period) or length < n:
                continue
            windows = bars[i:i + length // n * n, 1:].reshape(-1, n, 4)
            for x in windows:
                count = multiplicities(x)
                by[product].append(count)
                counts.append(count)
        assert len(counts) == expected
        product_summary = {}
        for code, group in sorted(by.items()):
            product_summary[code] = [stats(v) for v in zip(*group)]
        a, b = zip(*counts)
        result[period] = dict(anywhere=stats(a), far=stats(b), by_product=product_summary)
        print(period, stats(a), stats(b), flush=True)
    return result


def main(source):
    rev = verify()
    assert np.__version__ == "2.3.3"
    toy = exact()
    print("Exact risk gains", {k: toy[k]["gain"] for k in CFG["arms"]}, flush=True)
    markets = census(source)
    emit("evidence.json", dict(release=rev, finite=toy, market=markets))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
