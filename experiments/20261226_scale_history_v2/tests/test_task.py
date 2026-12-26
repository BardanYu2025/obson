import numpy as np
import torch

from src.trial import (
    gen,
    norm,
    questions,
    budget_query,
    decoded_state,
    Model,
    N,
    transfer,
)
from src.market import distances, locate


def test_discrete_and_scale():
    p = gen(32, 391)
    x, _, _, s = norm(p)
    xx, _, _, ss = norm(p * 4)
    torch.testing.assert_close(x, xx)
    torch.testing.assert_close(ss, s * 4)
    torch.testing.assert_close(questions(p), questions(p * 4))
    assert torch.allclose(transfer(4 * p)["swings"], 4 * transfer(p)["swings"])
    d, r = distances(p.numpy())
    for i in (1, 7, 19, 31):
        a = questions(p)[:, :, i - 1]
        j = (np.arange(len(r)), np.minimum((d[:, -1:] * i / N > d).sum(1), N - 1))
        np.testing.assert_allclose(a[:, 0].numpy(), j[1] + 1 - i)
        np.testing.assert_allclose(
            a[:, 1].numpy(), (r[j] - r[:, i - 1]) / (d[:, -1] / N), rtol=1e-5, atol=1e-5
        )
    v = budget_query(p, p, s.double(), questions(p).double())
    assert v["n"] > 0 and v["decoded_then_arithmetic"] == {
        "mae_time": 0.0,
        "mae_bp": 0.0,
    }


def test_changing_early_pace_only():
    a = torch.zeros((2, N, 4), dtype=torch.double)
    a[:, :, 1] = 1
    a[0, 0, 1] = 64
    a[1, 15, 1] = 64
    v = questions(a)
    assert torch.equal(a[0, -16:], a[1, -16:]) and torch.equal(
        norm(a)[3][:1], norm(a)[3][1:]
    )
    assert v[0, 0, 15] == 16 and v[1, 0, 15] == 1
    assert (v[:, 1] == 0).all()


def test_uniform_and_true_gaps():
    x = torch.zeros((1, N, 4), dtype=torch.double)
    x[:, :, 1] = 1
    assert not questions(x).any()
    d = np.arange(1, 513).reshape(1, -1)
    np.testing.assert_equal(
        locate(d, d, np.array([100.0])), [[100, 100, 0, 0, 100, 100]]
    )
    y = np.array([[[5, 7, 4, 6], [4, 5, 3, 5]]], dtype=float)
    a, r = distances(y)
    np.testing.assert_equal(a, [[4, 7]])
    np.testing.assert_equal(r, [[-1, 0]])


def test_record_only():
    torch.manual_seed(173)
    torch.set_num_threads(1)
    with torch.no_grad():
        z, out = decoded_state(Model(), gen(4, 617))
        assert z.shape == (4, 256) and out.shape == (4, 32, 4)
        assert torch.isfinite(out).all()
