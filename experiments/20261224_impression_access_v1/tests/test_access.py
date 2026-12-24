from itertools import product

import numpy as np

from src.audit import disjoint, multiplicities, separated
from src.witness import exact, preview, price_tape


def match(v, ids=None):
    if not v:
        return 0
    best = match(v[1:], None if ids is None else ids[1:])
    for j in range(1, len(v)):
        if v[0] == v[j] or (ids and ids[0] == ids[j]):
            continue
        sub = v[1:j] + v[j+1:]
        nxt = None if ids is None else ids[1:j] + ids[j+1:]
        best = max(best, 1 + match(sub, nxt))
    return best


def test_counts():
    for n in range(7):
        for v in product(range(3), repeat=n):
            assert disjoint(v) == match(v)
            for i in range(n + 1):
                assert separated(v[:i], v[i:]) == match(v, [0]*i + [1]*(n-i))


def test_wick_switch():
    x = price_tape(0, [1, 1, 0, 0])
    q = price_tape(0, [0, 0, 1, 1])
    assert np.array_equal(preview(x), preview(q))
    assert not np.array_equal(x, q)
    assert multiplicities(x) == (2, 1)
    assert multiplicities(q[::-1]) == (2, 1)
    assert multiplicities(x * 3) == (2, 1)
    m = 200 - x[:, [0, 2, 1, 3]]
    assert multiplicities(m) == (2, 1)


def test_equal_high_or_different_body():
    x = np.array([[10, 13, 9, 11]] * 8)
    assert multiplicities(x) == (0, 0)
    x[-1] = [10, 12, 8, 10]
    assert multiplicities(x) == (0, 0)
    x[-1] = [10, 12, 8, 11]
    assert multiplicities(x) == (1, 1)


def test_claims():
    a = exact()
    assert a["independent"]["by_context"] == 0.75
    assert a["fixed"]["fixed"] == a["switch"]["by_context"] == 0.50
    assert a["switch"]["fixed"] == a["invalid_peek"]["read"] == 0.625
    assert a["switch"]["risk"][0][3] == 0.50
    assert a["switch"]["risk"][3][0] == 0.75
