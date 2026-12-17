import numpy as np
from src.coverage import (
    contrasts,
    directions,
    amplitude,
    signs,
    END,
    blocks,
    projection,
)


def test_alignment():
    a = np.random.default_rng(400).normal(size=(22, 512))
    y, h = directions(a), contrasts(a)
    assert y.shape == (22, 481) and h.shape == (22, 81)
    assert np.array_equal(y[:, END - 31], signs(a))
    assert np.array_equal(h[:, 33], amplitude(a))
    for j in range(481):
        assert np.array_equal(y[:, j], np.sign(a[:, j + 1 : j + 32].sum(1)))
    for j in range(81):
        assert np.array_equal(
            h[:, j], np.sign(a[:, j : j + 47].mean(1) - a[:, j + 129 : j + 176].mean(1))
        )
    np.testing.assert_allclose(a, projection(a, 512), atol=1.0e-10)


def test_repeated_observations_do_not_grow_sample_size():
    pro = np.array(list("aaabbbccc"))
    when = np.array([0, 1, 2] * 3)
    y = np.array([[1, 0, -1]] * 9)
    a = np.zeros_like(y)
    b = np.eye(9, 3)
    x = blocks(pro, when, y, a, b)
    xx = blocks(pro, when, *[np.tile(t, (1, 31)) for t in (y, a, b)])
    assert x["contributing_parents"] == xx["contributing_parents"] == 9
    assert x["blocks"] == xx["blocks"] == 3
    np.testing.assert_allclose(x["proxy_se27"], xx["proxy_se27"])
