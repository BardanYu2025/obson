import numpy as np
import pytest
from audit import match, address, features, pairs, align, summarize
from geometry import twist, cosine


def dataset():
    t = 1440 * np.arange(4)[:, None] + np.arange(512)
    x = np.full((4, 512, 5), 101, dtype="i8")
    x[:, :, 0] = t
    x[:, :, 2] += 1
    v = np.ones((4, 512))
    return x, v


def test_pairing():
    desc = np.array([[1, 0], [3, 0], [1, 0], [1, 0], [3, 0], [1, 0], [1, 1]])
    assert match(desc).tolist() == [[0, 3, 1], [2, 5, 4]]
    x, v = dataset()
    for k in (8, 32, 128):
        result = list(pairs(x, v, k))
        assert len(result) == 2
        for _, t, u, s, low in result:
            assert len(s) == 638 and (s == 0.5).all() and low.all()
            assert np.all(u - t == 1440)
    x[0, 210, 2] += 1
    rows = list(pairs(x, v, 32))
    assert len(rows[1][1]) < len(rows[0][1])


def test_no_future():
    x, v = dataset()

    def get():
        return features(x, v, 8, np.array([0]), np.array([220]), address(x, 8)[-1])

    x[0, 212:220, 4] = [102, 101, 100, 103, 103, 97, 94, 102]
    x[0, 220, 4] = 107
    v[0, 211] = 65
    v[0, 220] = 17
    a, y, low = get()
    z = x[0, 211:220, 4]
    assert a[0, 4] == np.abs(107 - z[1:]).sum()
    assert a[0, 5] == np.abs(107 - (z[0] + np.cumsum(np.diff(z)[::-1]))).sum()
    assert y[0, 1] == 18 / 192
    v[:, 221:] = 1e8
    x[:, 221:, 1:] = 145
    assert all(np.array_equal(left, right) for left, right in zip((a, y, low), get()))


def test_timestamp():
    x, v = dataset()
    x[:, 251:, 0] += 5
    x[0, 251, 0] -= 2
    assert len(list(pairs(x, v, 32))[1][1]) < 638


def test_join():
    arr = np.array([[12, 4, 5, 3, 4, 2, 7, 8]], dtype=float)
    q = np.array([[12, 40000, 50000, 30000, 40000]])
    assert align(arr, q).tolist() == [[2, 7, 8]]
    q[0, 2] += 1
    with pytest.raises(ValueError):
        align(arr, q)


def test_equal():
    x = summarize(
        [(j, str(j % 12), np.r_[100, np.ones(12) * 50]) for j in range(20)],
        32,
        "early",
        1,
    )
    assert x["coverage"] and not x["passed"]
    assert not summarize([], 32, "later", 0)["passed"]


def test_rotation():
    rng = np.random.default_rng(81)
    x = rng.normal(size=(8, 13))
    x[2] = 0
    b = np.linalg.qr(rng.normal(size=(13, 9)))[0]
    assert np.array_equal(twist(x, b, 0), x)
    y = twist(x, b, 1)
    assert np.allclose(twist(y, b, -1), x) and np.allclose(
        np.linalg.norm(x, axis=1), np.linalg.norm(y, axis=1)
    )
    assert not np.allclose(cosine(x[3:]), cosine(y[3:]))
