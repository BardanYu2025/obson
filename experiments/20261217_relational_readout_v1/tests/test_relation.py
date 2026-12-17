import torch
import numpy as np
from src.model import relations, disagreement, metric, Learner, split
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


def test_diagonal():
    x = torch.randn(7, 16, 16, dtype=torch.double)
    a = relations(x)
    assert a.shape == (7, 6)
    assert a.sum(-1).abs().max() < 1.0e-12
    g = metric(x) @ metric(x).T
    for i in range(7):
        v = g[i, torch.arange(7) != i]
        torch.testing.assert_close(v[0] - v[2], a[i, 0] - a[i, 2])
    assert disagreement(x, x) < disagreement(x, x.roll(1, 0))
    assert disagreement(x * 0, x * 0) == 1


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


def test_separated(monkeypatch):
    from src import model

    a = torch.randn(8, 16, 16)
    y = a.clone()
    y[..., :4] = float("nan")
    monkeypatch.setattr(model, "READ", "learned")
    assert torch.equal(metric(y), metric(a))
    assert metric(a).shape == (8, 192)
    m = Learner()
    exact = m.terms(*batch(), True)
    monkeypatch.setattr(model, "READ", "mix")
    old = m.terms(*batch(), True)
    assert torch.equal(exact[:3], old[:3]) and not torch.equal(exact[3:], old[3:])
