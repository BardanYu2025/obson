import numpy as np
from chart import inverse, curve, stability, effect, witness


def test_sign_and_near_zero():
    for typ, tol in [("f4", 5e-7), ("f8", 2e-15)]:
        x = np.array(
            [-1e6, -4, -2 / 3, -1 / 3, -0.001, -1e-9, 0, 1e-9, 0.1, 1, 1e6], dtype=typ
        )
        y = curve(x)
        assert y.dtype == x.dtype and inverse(y).dtype == x.dtype
        np.testing.assert_allclose(inverse(y), x, rtol=tol, atol=0)
        assert np.min(np.diff(y) / np.diff(x)) > 0.66
        assert np.max(np.diff(y) / np.diff(x)) < 1.34


def test_rotation_order():
    q, _ = np.linalg.qr(np.random.default_rng(333).normal(size=(12, 12)))
    x = np.eye(12)
    assert max(stability(x, q.astype("f4")).values()) < 1e-6


def test_mixed():
    x = np.array([3.0, -1.0, 1.0, -3.0])
    assert effect(x) == 0
    assert effect(curve(x)) > 0


def test_four():
    a = witness()
    assert a["correct"] == 4 and a["margin"] > 0 and a["inverse_error"] < 1e-14
