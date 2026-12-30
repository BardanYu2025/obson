import numpy as np
import itertools
from evidence import both_sides, safe, paired_gain, sims
from check import observe, shifted
from support import bands


def example():
    rng = np.random.default_rng(21499)
    quotes = np.sort(rng.integers(1000, 1200, size=(18, 512, 4)), 2)[:, :, [1, 3, 0, 2]]
    return quotes


def test_fields():
    q = example()
    a, b = observe(q)
    x = q.copy()
    x[:, :, 0] = x[:, :, 1]
    x[:, :, 3] = x[:, :, 2]
    c, d = observe(x)
    for i, j in zip(a, c, strict=True):
        np.testing.assert_array_equal(i, j)
    assert not np.array_equal(b["turns"], d["turns"])
    y = q.copy()
    y[:, :, 1] *= 2
    y[:, :, 2] //= 2
    for k, v in observe(y)[1].items():
        np.testing.assert_array_equal(v, b[k])
    for u, v in zip(a, both_sides(3 * q[:, :, 1:3]), strict=True):
        np.testing.assert_allclose(u, v, atol=1e-12)
    for v in both_sides(np.full((1, 512, 2), 1732)):
        np.testing.assert_allclose(v, 0, atol=1e-12)


def test_conjunction():
    s = np.array(
        [
            [[1, 1, 1], [5, 6, 0], [4, 2, 2], [8, 9, 4]],
            [[0, 1, 1], [1, 2, 1], [1, 0, 2], [0, 3, 4]],
        ]
    )
    r, b = safe(s)
    np.testing.assert_array_equal(r, [2, 0])
    assert not b[1].any()
    assert ((s[:, 1:].sum(2) > s[:, :1].sum(2))[b]).all()


def test_center():
    x = np.arange(54).reshape(18, 3).astype(float)
    q = np.arange(4)
    pair = np.array([[4, 5], [4, 7], [8, 8], [14, 7]])
    g = np.array([0, 0, 0, 1])
    d = x[pair[:, 1]] - x[pair[:, 0]]
    target = (x[q] * d).sum() - np.mean(
        [
            (x[q] * d[list(perm) + [3]]).sum()
            for perm in itertools.permutations([0, 1, 2])
        ]
    )
    np.testing.assert_allclose(
        paired_gain(dict(a=x), q, pair, g).sum(), 100 * target, atol=1e-9
    )


def test_scores():
    x = both_sides(example()[:, :, 1:3])
    q = np.arange(4)
    h = np.broadcast_to(np.arange(4, 9), (4, 5))
    s = sims(x, q, h)
    for k, v in enumerate(x):
        np.testing.assert_allclose(s[:, :, k], v[:4] @ v[4:9].T, atol=1e-12)
    assert shifted(x, q, h).shape == (4,)
    assert bands(q, dict(s=q))["effective"] == 4


def test_all_sliding_lags():
    h = example()[:, :, 1:3]
    v = both_sides(h)[1]
    mid = np.log(h).mean(2)
    expected = []
    for lag in (2, 4, 8, 16, 32, 64, 128, 256):
        a = mid[:, lag:] - mid[:, :-lag]
        expected.append(a / np.linalg.norm(a, axis=1, keepdims=True))
    np.testing.assert_allclose(np.column_stack(expected) / np.sqrt(8), v, atol=1e-12)
