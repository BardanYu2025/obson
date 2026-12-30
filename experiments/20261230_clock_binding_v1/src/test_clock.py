import numpy as np
import pytest
from frames import view, lookup
from order import order, check_versions, reverse, complexity
from audit import scalar_test, coverage, algebra


def history():
    x = np.full((32, 15, 4), 50, dtype=int)
    x[1, 1, 1] = 54
    x[1, 10, 2] = 47
    x[25] = reverse(x[1])
    x[3, 3, 1] = 55
    x[3, 4, 2] = 49
    return x.reshape(480, 4)


def test_price_and_ties():
    v = np.array([[9, 12, 8, 10], [11, 11, 7, 8], [8, 12, 7, 9]])
    assert order(v[None])[0] == 0 and order(v[:2][None])[0] == 1
    assert order(v[2:][None])[0] == 0 and order(reverse(v[:2])[None])[0] == -1
    assert np.array_equal(view(v, 3), view(reverse(v), 3))
    assert np.array_equal(view(v, 1), v)
    assert np.array_equal(reverse(v)[0], [9, 12, 7, 8])


def test_hidden_and_visible():
    x = history()
    b, w = view(x, 5), view(x, 15)
    rows, pair = check_versions(x, b, w, [])
    assert (rows["fine"], rows["visible"], rows["fine_only"]) == (3, 2, 1)
    assert rows["identical_five"] == 0
    assert pair == (1, 25, -1, 0)
    assert not scalar_test(b, w, pair)
    x[4 * 15 : 5 * 15] = x[25 * 15 : 26 * 15]
    assert scalar_test(view(x, 5), view(x, 15), pair)
    assert np.array_equal(view(x, 15), view(view(x, 5), 3))


def test_coarse_not_price_identity():
    x = history()
    y = x.copy()
    y[15:30] = reverse(x[15:30])
    assert not np.array_equal(x, y)
    assert not np.array_equal(view(x, 5), view(y, 5))
    assert np.array_equal(view(x, 15), view(y, 15))
    assert not complexity(np.ones_like(x))


def test_exact_five_collision():
    x = np.full((480, 4), 50, dtype=int)
    x[6, 1] = 51
    x[9, 2] = 49
    rows, pair = check_versions(x, view(x, 5), view(x, 15), [])
    assert pair is None and rows["identical_five"] == rows["fine_only"] == 1
    assert np.array_equal(view(x[:15], 5), view(reverse(x[:15]), 5))


def test_safe_time():
    x = history()[:30]
    t = np.arange(30)
    a = t[::5]
    rows = np.column_stack([a, view(x, 5)])
    assert lookup(t, x, (a, rows, np.arange(6)), 5) is None
    assert np.array_equal(lookup(t, x, (a, rows, np.zeros(6)), 5), view(x, 5))
    with pytest.raises(ValueError):
        lookup(t + 1, x, (a, rows, np.zeros(6)), 5)
    rows[2, 1] += 1
    with pytest.raises(ValueError):
        lookup(t, x, (a, rows, np.zeros(6)), 5)


def test_shortcuts():
    e = algebra()
    assert (
        e["additive_common"] == 0 and e["additive_per_record"] > 0 and e["across"] == -1
    )
    r = [
        ["a", "x", i, v, 1, 2, 1, s, False]
        for i, (v, s) in enumerate([(0, 1), (1, -1), (40320, 0)])
    ]
    x = coverage(r)
    assert x["simple_score"] == 0.5 and x["effective"] == 1.8
    assert coverage([])["simple_score"] is None
