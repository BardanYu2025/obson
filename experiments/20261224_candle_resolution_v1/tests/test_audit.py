import torch
from src.identity import CFG
from src.net import State, contact, shape_coordinates
from src.audit import digest
from src.measure import cases, wicks, turns, price, run, response
from src.series import candles, order_cases

torch.set_num_threads(1)


def test_loss():
    r = torch.tensor([-2.0, 0.0, 1.0], requires_grad=True)
    w, p = contact(r)
    ((w - 2).abs() + p).sum().backward()
    assert torch.equal(w, torch.tensor([0.0, 0.0, 1.0]))
    assert torch.equal(r.grad, -torch.ones_like(r))
    x = torch.tensor([[[2.0, 2.0, 2.0, 2.0], [2.0, 5.0, 1.0, 3.0]]])
    assert torch.equal(shape_coordinates(x), shape_coordinates(8 * x - 2))
    assert not shape_coordinates(x)[0, 0].any()


def test_superposition_vs_locations():
    for arm in "AD":
        net = State(arm)
        x = torch.zeros(1, 512, CFG["d"])
        x[:, 37] = 1
        r = net.read(net.write(x), 512)
        assert r[:, 37].abs().sum() > 0
        assert bool(r[:, 36].abs().sum() == 0) == (arm == "D")
        assert net.write(x).shape == (1, 4094)
        if arm == "D":
            torch.testing.assert_close(
                net.write(x[:, :100]),
                net.write(x),
                rtol=0,
                atol=24 * torch.finfo(x.dtype).eps,
            )


def test_pair():
    init = set()
    a, _ = candles(torch.Generator().manual_seed(98), 1, 512)
    for arm in CFG["arms"]:
        torch.manual_seed(789)
        m = State(arm)
        init.add(digest(m, True))
        for n in (1, 2, 16, 128, 512):
            x = a[:, :n]
            z = m.encode(x)
            assert z.shape == (1, 4096)
            y, _ = m.decode(z.detach().clone())
            assert (wicks(y) >= 0).all() and y[0, 0, 0] == 0
            assert torch.isfinite(y).all()
            if n < 512 and m.addressed:
                assert not z[:, 8 * n :].any()
        loss = m(a)
        loss.backward()
        assert all(
            torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None
        )
        if arm == "D":
            orig = z.detach()
        if arm == "E":
            assert torch.equal(orig, z.detach())
            assert m.enc[0].basis.grad.abs().sum() > 0
    assert len(init) == 1


def test_cases():
    x = order_cases(11, 4)
    h, lower = cases(x)
    assert torch.equal(h, torch.tensor([48, 206, 120, 120] * 4))
    assert torch.equal(lower, torch.tensor([120, 120, 48, 206] * 4))
    with torch.no_grad():
        z, _ = run(State("P"), x, False)
        assert torch.equal(z[::4] - z[1::4], z[2::4] - z[3::4])
    y, t = candles(torch.Generator().manual_seed(22), 4, 512)
    stats = price(y, y, t)
    assert (
        stats["four"]
        == stats["one"]
        == stats["exact_zero"]
        == stats["turn_recall"]
        == 1.0
    )
    assert stats["fake"] == stats["turn_false"] == 0.0
    assert turns(
        torch.tensor([[[1.0, 1.0, 1.0, float(i)] for i in (1, 2, 0, 4, 4)]])
    ).tolist() == [[1, -1, 0]]

    class Identity:
        def encode(self, x):
            return x.flatten(1)

        def decode(self, z):
            return z.reshape(len(z), 512, 4), None

    assert response(Identity(), y, t, y.flatten(1), y, [-2, -1])["isolated"] == 1.0


def test_bounds():
    from src.bounds import upper
    import numpy as np

    q = np.array([[[100.0, 102.0, 98.0, 101.0], [101.0, 102.0, 99.0, 100.0]]])
    p = np.array([[[103.0, 105.0, 93.0, 95.0], [101.0, 106.0, 97.0, 100.0]]])
    assert np.array_equal(
        upper(q, p),
        np.array([[[103.0, 103.0, 95.0, 95.0], [101.0, 102.0, 99.0, 100.0]]]),
    )
