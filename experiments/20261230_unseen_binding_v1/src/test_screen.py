import numpy as np
import pytest

from screen import choose, facts, locations, swap, verify_four, visit, touch, support


def example():
    x = np.full((512, 5), 100, dtype="i8")
    x[:, 0] = np.arange(512)
    x[2, 2] = 125
    x[3, 3] = 75
    x[425, 2] = 140
    x[426, 3] = 60
    for j, d in [(32, 3), (308, -4)]:
        for a, k in [(j, d), (j + 4, -d)]:
            x[a : a + 3, 4] += k
            x[a + 1 : a + 4, 1] += k
    x[:, 2] = np.maximum(x[:, 2], np.maximum(x[:, 1], x[:, 4]))
    x[:, 3] = np.minimum(x[:, 3], np.minimum(x[:, 1], x[:, 4]))
    return x


def test_four():
    x = example()
    a, b = choose(*locations(x))
    assert (a.j, a.w, b.j, b.w) == (32, 4, 308, 4)
    assert verify_four(x, a, b, facts(x)) == [-1, -1, -1]
    assert np.array_equal(swap(swap(x, a), a), x)
    assert not np.array_equal(x, swap(x, a))


def test_grid_and_join():
    x = example()
    x[34:, 0] += 1
    with pytest.raises(ValueError, match="time"):
        visit(x, 32, 4)
    assert not locations(x)[0]
    x = example()
    x[40, 1] = 99
    with pytest.raises(ValueError, match="joint"):
        visit(x, 32, 4)


def test_extreme():
    x = example()
    x[32, 2] = 197
    a = visit(x, 32, 4)
    assert facts(x) != facts(swap(x, a))
    assert not locations(x)[0]


def test_controls():
    x = example()
    a, b = choose(*locations(x))
    assert touch(a, b._replace(close_ranges=((99, 100), (100, 106)))) == 0
    assert touch(a, b._replace(close_ranges=((96, 104), (99, 106)))) == 0
    assert touch(a, b._replace(close_ranges=((96, 100), (96, 100)))) == 0
    # Alter the sign of the late extrema comparison by changing two wicks.
    x[308, 2] = 110
    x[312, 3] = 90
    b = visit(x, 308, 4)
    assert verify_four(x, a, b, facts(x)) == [1, -1, -1]


def test_summaries():
    assert support([])["mean_score"] is None
    p = support([("test", 0, 1, 1), ("test", 0, 1, -1), ("test", 1, 1, 0)])
    assert (
        p["mean_score"] == 0.5
        and p["effective_blocks"] == 1
        and not p["local_candidate"]
    )


def test_geometry():
    x = example()
    a, b = choose(*locations(x))
    raw = np.stack(
        [
            y[:, 1:].reshape(-1) - 100
            for y in (x, swap(x, a), swap(x, b), swap(swap(x, a), b))
        ]
    )
    u = np.random.default_rng(102).normal(size=(4, 32))
    for base in [raw, u, np.column_stack((raw, 200 * np.array([1, -1, -1, 1])))]:
        z = base / np.linalg.norm(base, axis=1, keepdims=True)
        k = z @ z.T
        same = (k[0, 3] + k[1, 2]) / 2
        diff = (k[0, 1] + k[0, 2] + k[3, 1] + k[3, 2]) / 4
        m, p, q, h = (
            np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]])
            @ z
            / 4
        )
        assert np.isclose(same - diff, 2 * h @ h - p @ p - q @ q)
        if base is raw:
            assert np.allclose(h, 0) and same < diff
