from itertools import product
import numpy as np
from market import predict, coverage, floor, UNIT, CAP, audit


def test_level_and_repeat():
    x = np.array([[-5, -5, -5, 0, 5, 5]]) * (UNIT // 10)
    assert (
        predict(x, False).tolist()
        == (np.array([[-8, -10, -12, -10, -8, -10]]) * (UNIT // 10)).tolist()
    )
    assert (
        predict(x, True).tolist()
        == (np.array([[-8, -6, -4, -2, 6, 4]]) * (UNIT // 10)).tolist()
    )


def test_all_pairs():
    x = np.array(list(product(range(-2, 3), repeat=5))) * UNIT
    i, j = np.triu_indices(x.shape[1], 1)
    lo = np.maximum(0, (abs(x[:, i] - x[:, j]) - CAP * (j - i)).max(1))
    np.testing.assert_array_equal(floor(x), lo)
    for k in [True, False]:
        y = predict(x, k)
        r = np.ptp(y - x, axis=1)
        assert (lo <= r).all()
        flags = abs(x[:, i] - x[:, j]) > r[:, None]
        np.testing.assert_array_equal(flags.mean(1), coverage(x, r))
        assert np.all(
            ~flags | (np.sign(x[:, i] - x[:, j]) == np.sign(y[:, i] - y[:, j]))
        )


def test_saturation():
    x = np.array([[0, 10, 10, 10, 10, 10]]) * UNIT
    assert floor(x)[0] == 10 * UNIT - CAP
    assert np.all(audit(np.ones((2, 512, 4)))["closed_coverage"] == 0)
    x = np.random.default_rng(221).integers(-CAP, CAP + 1, (120, 512)).cumsum(1)
    assert np.abs(predict(x, True) - x).max() <= 3 * UNIT // 10
