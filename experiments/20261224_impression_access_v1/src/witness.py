"""Exact finite observation channels. No neural model or fitted parameter."""
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product

import numpy as np

from .identity import CFG


def price_tape(ctx, bits):
    # Absolute integer quotes. The only cue to the context is order.
    a = np.tile([100, 101, 99, 100], (CFG["n"], 1))
    steps = np.array([100, 101, 100, 99, 100])[::1 - 2 * ctx]
    o, c = steps[:-1], steps[1:]
    a[5:9] = np.stack([o, np.maximum(o, c) + 1, np.minimum(o, c) - 1, c], 1)
    for p, bit in zip(CFG["slots"], bits, strict=True):
        a[p - 1] = (100, 101 + bit, 98 + bit, 100)
    return a


def preview(x):
    # Difference BEFORE conversion: using log H - log L can leak placement.
    o, h, l, c = x.T
    return np.stack([o, c, h - l], 1)


def rows(law):
    assert law in CFG["arms"]
    out = []
    seen = {}
    for s in range(2):
        for w in product(range(2), repeat=4):
            pair = 2 * s if law == "switch" else 0
            if law != "independent" and w[pair] != w[pair + 1]:
                continue
            x = price_tape(s, w)
            a = preview(x)
            assert np.array_equal(seen.setdefault(s, a), a)
            assert tuple(x[np.array(CFG["slots"]) - 1, 1] - 101) == w
            out.append((s, w))
    assert not np.array_equal(seen[0], seen[1])
    assert Counter(map(tuple, seen[0])) == Counter(map(tuple, seen[1]))
    return out


def risk(data, pick, mode="read"):
    # Conditional mean is the exact minimum MSE on this finite uniform law.
    # Context and location both visible even when no quote is revealed.
    groups = defaultdict(list)
    for s, w in data:
        i = pick(s, w)
        key = (s, i, w[i] if mode == "read" else None)
        groups[key].append(w)
    total = Fraction()
    for (_, i, _), ws in groups.items():
        for j in range(4):
            if i == j:
                continue
            p = Fraction(sum(w[j] for w in ws), len(ws))
            total += len(ws) * p * (1 - p)
    return total / len(data)


def exact():
    answer = {}
    for law in CFG["arms"]:
        data = rows(law)
        grid = {}
        for ij in product(range(4), repeat=2):
            def address(s, w):
                return ij[s]

            no_read = risk(data, address, "blind")
            assert no_read == Fraction(3, 4)
            grid[ij] = risk(data, address)
        fixed = min(grid[i, i] for i in range(4))
        active = min(grid.values())
        answer[law] = dict(
            scenes=len(data),
            blind=0.75,
            fixed=float(fixed),
            by_context=float(active),
            gain=float(fixed - active),
            risk=[[float(grid[i, j]) for j in range(4)] for i in range(4)],
        )
    data = rows("independent")

    def leaky(s, w):
        # Address alone says nothing about each marginal, yet creates dependence.
        return 0 if w[0] == w[2] else 1

    answer["invalid_peek"] = dict(
        blind=float(risk(data, leaky, "blind")), read=float(risk(data, leaky))
    )
    assert [answer[k]["gain"] for k in CFG["arms"]] == [0, 0, 0.125]
    assert answer["invalid_peek"] == {"blind": 0.75, "read": 0.625}
    return answer
