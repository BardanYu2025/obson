import torch
from src.net import State, unit, features, legal, label, price_loss
from src.series import candles, crosses, events, scaled_windows, order_cases
from src.audit import digest, gradients
from src.measure import cases, price, run
from src.identity import CFG

torch.set_num_threads(1)


def test_scale():
    x, tick = candles(torch.Generator().manual_seed(211), 4, 512)
    for arm in "SJKP":
        m = State(arm)
        m.gates.data.fill_(0.2)
        for n in (1, 2, 16, 512):
            a = x[:, :n]
            z = m.encode(a)
            w = m.encode(a * 4)
            assert z.shape == (4, 4096) and not z[:, 8 * n :].any()
            assert torch.equal(z[:, 3:], w[:, 3:])
            assert torch.equal(m.decode(z.clone())[0] * 4, m.decode(w)[0])
            assert torch.isfinite(m.decode(z)[0]).all()
            if n > 1:
                assert torch.equal(m.predict(z), m.predict(w))
        b = torch.zeros_like(x)
        assert torch.equal(unit(b), torch.ones(4))
        assert torch.isfinite(m.decode(m.encode(b))[0]).all()
        b[:, 200:] = 3
        assert (unit(b) > 0).all()


def test_counterexamples():
    for n in (16, 64, 512):
        for low in (0, 1):
            x = crosses(n, low)
            assert torch.equal(x, legal(x))
            assert (x[:, 0, 0] == 0).all()
            s = unit(x)
            assert torch.equal(s.reshape(-1, 4), s[::4, None].expand(-1, 4))
            y = label(x)[:, low].reshape(-1, 4)
            assert torch.equal(y, y[:, :1] * y.new_tensor([1, -1, -1, 1]))
            assert (y[:, 0] > 0).all()
            assert (x[0::4] - x[1::4]).equal(x[2::4] - x[3::4])
            z = State("P").encode(x[:8]).double()
            assert torch.equal(z[0::4] - z[1::4], z[2::4] - z[3::4])


def test_common():
    x, t = candles(torch.Generator().manual_seed(66), 4, 128)
    q = events(torch.Generator().manual_seed(4), 8, 16)
    states = set()
    for a in CFG["arms"]:
        torch.manual_seed(21)
        m = State(a)
        states.add(digest(m))
        main_loss, r = m.losses(x, q)
        z = m.encode(x)
        if a == "S":
            stem = z.detach()
            first = (main_loss.item(), r.item())
        if a == "J":
            assert torch.equal(z, stem)
            assert first == (main_loss.item(), r.item())
        g = gradients(m, main_loss, r)
        assert (g["query"] > 0) == (a in "JK") and g["price"] > 0
        (main_loss + r).backward()
        assert m.ask.weight.grad.norm() > 0
    assert len(states) == 1


def test_legal_and_order():
    a, b = scaled_windows()
    for x in (a, b):
        assert torch.equal(legal(x), x)
        assert price_loss(x, x, unit(x)) == 0
        assert features(x).size() == x.size()
    assert torch.equal(a[:, :384], b[:, :384])
    assert price(a, a, torch.ones(len(a), 1))["four"] == 1
    x = order_cases(12, 10)
    h, lo = cases(x)
    assert (h < lo).tolist() == [True, False, False, True] * 10
    z, y = run(State("J"), x)
    assert z.shape == (40, 4096) and y.shape == x.shape


def test_independent_readout_and_diagnostic_invariance():
    m = State("J")
    x = events(torch.Generator().manual_seed(242), 4, 16)
    z = m.encode(x).detach().clone()
    prices = m.decode(z)[0]
    preds = m.predict(z)
    x.zero_()
    assert torch.equal(prices, m.decode(z)[0])
    assert torch.equal(preds, m.predict(z))
    assert torch.equal(m.predict(z * 1.0), preds)
    # The affine reader sees no scale, anchor, true indices or padded rows.
    z[:, 1:3] = torch.tensor([10.0, 50.0])
    z[:, 128:] = 100
    assert torch.equal(preds, m.predict(z))


def test_synthetic_positive_control():
    for n in (16, 64, 512):
        for low in (0, 1):
            x = crosses(n, low)
            score = x[:, :-1, 1 + low] * (1 - 2 * low)
            # An explicit oracle matcher proves the synthetic task is solvable;
            # it is never passed into a training or evaluation path.
            choices = torch.softmax(32 * score, 1)
            assert torch.allclose(
                (choices * x[:, 1:, 3]).sum(1), label(x)[:, low], atol=1e-4, rtol=1e-4
            )
