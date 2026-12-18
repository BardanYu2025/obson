import torch
import numpy as np
from src.verify import (
    nearest,
    Model,
    apply,
    matched,
    independent,
    strength,
    encode,
    one,
)


def test_quant():
    a = np.arange(-10000, 10000)
    assert np.array_equal(nearest(a, 256), np.rint(a / 256))


def test_extreme_integer():
    torch.manual_seed(942)
    model = Model()
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0, 2)
    x = np.arange(-2048, 2048).reshape(2, 512, 4)
    assert apply(model, x, True).shape == x.shape


def test_counterfactual():
    p = matched(16)
    u = strength(p)
    np.testing.assert_allclose(u[1::3], np.roll(u[2::3], 32, axis=1), atol=1.0e-10)
    assert one(p, [Model()], False).shape == (16, 3)


def test_boundary():
    p = independent(16)
    q = p.copy()
    m = np.broadcast_to((np.arange(512) // 8) % 2 == 0, p.shape[:2])
    q[~m] *= 2.0
    assert np.array_equal(encode(p, m), encode(q, m))
    assert np.array_equal(strength(p)[:, ::2], strength(q)[:, ::2])
    assert not np.array_equal(strength(p)[:, 1::2], strength(q)[:, 1::2])
