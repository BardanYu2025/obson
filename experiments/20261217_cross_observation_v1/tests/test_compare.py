import torch
import numpy as np
from src.model import metric, Learner, split
from src.run import train_step, reload_model
from src.stream import data
from src.assess import analog_data, analogues, readback

torch.set_num_threads(2)


def batch():
    return data(np.random.default_rng(4213), 6)


def test_price():
    model = Learner()
    x = batch()[1]
    s = readback(model.state, x)
    assert s["code_bytes"] == 1024 and s["residual_bytes"] == 16384
    z, r = model.state.pack(x)
    res = reload_model(model, {}).state.restore(z, r)
    torch.testing.assert_close(res, x, rtol=0, atol=1.0e-11)
    assert torch.allclose(metric(z).norm(dim=1), torch.ones(len(x)))


def test_route():
    a = Learner()
    b = reload_model(a, {})
    one, two = [
        train_step(
            n,
            torch.optim.AdamW(n.parameters(), lr=0.001, foreach=False),
            batch(),
            flag,
            True,
        )
        for n, flag in [(a, True), (b, False)]
    ]
    assert (
        one[0][:6] == two[0][:6]
        and one[1]["norms"][-1] > 0
        and two[1]["norms"][-1] == 0
    )
    assert not torch.equal(a.state.read[1].weight, b.state.read[1].weight)


def test_independent():
    a, b, t, n = batch()
    assert torch.equal(a[:, 1:, 1:], b[:, :-1, 1:])
    assert not torch.equal(b, t)
    assert all(not x[:, 0, 0].any() for x in [a, b, t])
    z, m, h = split(b, n)
    alt = b.clone()
    alt[m.expand_as(b) == 0] = 1000.0
    assert torch.equal(split(alt, n)[0], z)


def test_no_heads():
    q = analog_data(7)
    m = Learner(depth=0)
    y = analogues(m.state, q)
    for p in [*m.state.decode.parameters(), *m.delta.parameters()]:
        p.data.fill_(torch.nan)
    assert np.array_equal(analogues(m.state, q), y)
    assert y.shape == (3, 7)
    local = Learner(depth=0)
    train_step(local, torch.optim.AdamW(local.parameters()), batch(), True, True)


def test_constructive():
    from src.model import clock, cross_risk

    t = clock().double()
    z = torch.randn(4, 16, 16, dtype=torch.double)
    # Any finite target in the 16 time modes has a code, while eleven other learned columns remain free.
    x = torch.randn(4, 512, 4, dtype=torch.double)
    y = torch.randn(4, 512, 4, dtype=torch.double)
    eye = torch.eye(12)[0]
    a = z.float().clone()
    b = z.float().clone()
    a[:, :, 4] = y[..., :2].sum(-1).float() @ t.float() / 512
    b[:, :, 4] = x[..., :2].sum(-1).float() @ t.float() / 512
    assert cross_risk(a, b, x, y, t.float(), eye, True) < 1.0e-10
    assert torch.allclose(
        t.T @ t / 512.0, torch.eye(16, dtype=torch.double), atol=1.0e-6
    )


def test_price_unseen():
    z = torch.randn(3, 16, 16)
    u = z.clone()
    u[:, :, :4] = float("nan")
    assert metric(z).shape == (3, 192) and torch.equal(metric(u), metric(z))


def test_no_gradient_or_leak():
    from src.model import other_target

    a, b, t, n = batch()
    model = Learner()
    z = model.state.encode(b)
    twin = t.clone()
    twin[:, 105, 1] += 3.0
    assert not torch.equal(
        other_target(t, model.state.time), other_target(twin, model.state.time)
    )
    torch.testing.assert_close(z, model.state.encode(b))
    g = torch.autograd.grad(model.terms(a, b, t, n, False)[-1], model.axis)[0]
    assert 0 < g.norm() < 1.0e6
