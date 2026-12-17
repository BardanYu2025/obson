import numpy as np
import torch
from src.model import clock, split, margins, Learner
from src.run import train_step, reload_model
from src.assess import readback
from src.stream import data

torch.set_num_threads(2)


def batch():
    return data(np.random.default_rng(35432), 3)


def test_basis():
    t = clock()
    torch.testing.assert_close(t.T @ t / 512, torch.eye(16), atol=3e-6, rtol=0)
    assert t.mean(0).abs().max() < 1e-6
    a, b, c = batch()
    assert (a[:, 1:, :][:, :, 1:] == b[:, :-1, :][:, :, 1:]).all()
    assert not a[:, 0, 0].any() and not b[:, 0, 0].any()


def test_lift():
    model = Learner()
    info = readback(model.state, batch()[1])
    assert (
        info["changed"] == 0
        and info["code_bytes"] == 1024
        and info["residual_bytes"] == 16384
    )
    val = batch()[1]
    net = reload_model(model, {})
    z, res = model.state.pack(val)
    torch.testing.assert_close(net.state.restore(z, res), val, atol=1.0e-11, rtol=0)
    assert not torch.allclose(net.state.restore(z, res.roll(1, 0)), val)


def test_hidden_blind():
    x = batch()[1]
    net = Learner()
    for n in (32, 64, 128):
        v, m, h = split(x, n)
        y = x.clone().reshape(3, -1, n, 4)
        y[:, :, n // 4 : 3 * n // 4] = 772
        y[:, :, 3 * n // 4, 0] = 89
        x1, m1, h1 = split(y.reshape_as(x), n)
        assert torch.equal(x1, v) and torch.equal(m1, m)
        assert torch.equal(net.state.encode(x1, m1), net.state.encode(v, m))
        assert not torch.equal(h, h1)
        assert h[:, :, 0, 0].abs().sum() == 0 and (m.sum() == 3 * 256)


def test_grads():
    a = Learner()
    b = reload_model(a, {})
    aa, bb = [
        train_step(
            n,
            torch.optim.AdamW(n.parameters(), lr=0.001, foreach=False),
            batch(),
            flag,
            True,
        )
        for n, flag in [(a, True), (b, False)]
    ]
    assert aa[0][:5] == bb[0][:5]
    assert aa[1]["norms"][4] > 0 and bb[1]["norms"][4] == 0
    assert not torch.equal(a.state.read[1].weight, b.state.read[1].weight)


def test_conditional_swap():
    x, y = [torch.randn(3, 2, 16) for _ in range(2)]
    assert torch.equal(margins(x, y), -margins(x.flip(1), y))
    assert torch.equal(margins(x, y), -margins(x, y.flip(1)))
    assert not margins(x * 0.0, y).any()


def test_one_code():
    model = Learner()
    x = batch()[1]
    z = model.state.encode(x)
    assert z.shape == (3, 16, 16)
    assert torch.isfinite(z).all()
    assert not torch.allclose(z, model.state.encode(x.flip(1)))
    torch.testing.assert_close(z[:1], model.state.encode(x[:1]), rtol=1e-4, atol=1e-6)


def test_whitening():
    from src.run import white

    x = np.random.default_rng(504).normal(size=(256, 16, 16))
    x[:, :, 0] *= 4
    w, r = white(x)
    assert np.linalg.cond(w) < 5 and np.linalg.cond(w) > 2
    assert r["top"] > 0.4
    np.testing.assert_allclose(x @ w @ np.linalg.inv(w), x, atol=1.0e-10)
