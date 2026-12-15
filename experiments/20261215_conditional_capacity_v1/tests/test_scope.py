import numpy as np
import torch
import pytest
from src.qualify import (
    truth,
    encode,
    readback,
    correctness,
    terms,
    price_excursion,
    pairs,
    addresses,
)
from src.prototype import fake, lag_fields, target, Read, Write, LAGS

torch.set_num_threads(2)


def test_matches_independent_operator_and_offset():
    x = fake(torch.Generator().manual_seed(911), 3).double()
    for s, e in [(0, 512), (403, 512), (163, 272)]:
        u = x[:, s:e]
        p, h = lag_fields(u)
        for lag in [1, 7, 13, 24]:
            v = terms(u.numpy(), lag)
            d = price_excursion(u.numpy(), lag)
            np.testing.assert_allclose(v, p[:, :, :, :lag].sum(-1).numpy(), atol=1e-9)
            np.testing.assert_allclose(d, h[:, :, :, :lag].amax(-1).numpy(), atol=1e-9)
            val, amt = target(x, s, e, lag)
            np.testing.assert_allclose(val, v.sum(1), atol=1e-9)
            np.testing.assert_allclose(amt, d.max(1), atol=1e-9)
    assert not {7, 13}.intersection(LAGS)


def test_same_prices_different_wicks_and_order():
    z = np.zeros((2, 512, 4))
    z[:, 410, :] = [2, 2, 0, 0]
    z[0, 409, 1] = 3
    z[1, 411, 1] = 3
    np.testing.assert_array_equal(z[0, :, 3], z[1, :, 3])
    assert np.array_equal(z[:, :, 1].max(1), [3, 3])
    assert truth(z, 403, 512)[0][:, 0].tolist() == [1, -1]
    z[:] = 0
    z[:, 418, 1] = 10
    z[:, 418, 2] = -8
    assert truth(z, 403, 512)[1].max() == 10
    z[:, 402, 1] = 200
    assert truth(z, 403, 512)[1].max() == 10


def test_real_bytes_and_readonly():
    x = fake(torch.Generator().manual_seed(16), 6)
    a = x.numpy().copy()
    v = encode(a)
    assert all(y.nbytes == 6 * 512 for y in v.values())
    a[:] = np.nan
    for y, h in readback(v, 403, 512).values():
        assert y.shape == h.shape == (6, 2) and np.isfinite(h).all()
    m, h = Write(), Read()
    z = m(x)
    assert z.shape == (6, 256) and z.nbytes == 6 * 512
    y, v = h(z, 403, 512, 7)
    for task in (y, v):
        grad = torch.autograd.grad(task.mean(), m.skip.weight, retain_graph=True)[0]
        assert grad.isfinite().all() and grad.norm() > 0
    p = h(z.detach(), 403, 512, 7)
    assert torch.equal(p[0], y.detach()) and torch.equal(p[1], v.detach())
    assert not torch.equal(h(z, 163, 272, 7)[0], y)
    with pytest.raises(ValueError):
        h(x, 0, 512, 7)
    with pytest.raises(ValueError):
        h(z.float(), 0, 512, 7)


def test_neither_fixed_ranking_nor_always_flip():
    gold = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])
    bank = [(str(k), 0, 0, 0, 10) for k in range(4)]
    query = [("q", 1, 0, 100, 199)] * 4
    ids = pairs(bank, query, gold, gold)
    assert len(ids) == 8 and (correctness(gold, gold, ids) == 1).all()
    static = np.repeat(gold[:, :1], 2, axis=1)
    assert correctness(static, static, ids).mean() == 0.75
    assert correctness(static, static, ids)[1::2].mean() == 0.5
    assert correctness(np.zeros_like(gold), gold, ids).mean() == 0.5
    with pytest.raises(ValueError):
        pairs(query, bank, gold, gold)


def test_holdout_rejected():
    with pytest.raises(ValueError):
        addresses([], [], 1, "holdout")
