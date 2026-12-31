import torch
from model import N
from skeleton import Study, coeff, lift, detail, logprices, conditional, hole
from paths import tape
from trial import advance, get
from objective import price

torch.set_num_threads(1)


def test_blind_target():
    x = tape(24, 15)
    y = x.clone()
    y[:, 7:17] *= 2
    a, b, c = hole(x, 7, 10)
    d, e, f = hole(y, 7, 10)
    assert torch.equal(a, d) and torch.equal(b, e)
    assert not torch.equal(c, f)
    x = torch.randn(80, N, dtype=torch.double)
    y = x.clone()
    y[:, 8:12] += 5
    assert torch.equal(conditional(x, y)[:, 8:12], conditional(x, x)[:, 8:12])


def test_power_and_gradient():
    x = torch.randn(4, N, 4, dtype=torch.double, requires_grad=True)
    a = torch.randn(4, 4, dtype=torch.double, requires_grad=True)
    u = torch.linalg.qr(torch.randn(N, 4, dtype=torch.double))[0]
    y = lift(a, u) + detail(x, u)
    torch.testing.assert_close(coeff(y, u), a)
    torch.testing.assert_close(
        y.square().sum(), a.square().sum() + detail(x, u).square().sum()
    )
    g = torch.autograd.grad(coeff(y, u).square().sum(), x)[0]
    assert g.abs().max() < 1.0e-12
    torch.testing.assert_close(lift(coeff(x, u), u) + detail(x, u), x)


def test_synthetic_updates():
    x, s, h = get(25)
    for code in "PXMANHLF":
        torch.manual_seed(5)
        n = Study()
        n.prepare(code)
        assert set(map(id, n.parameters())) == set(
            id(p) for ps in n.groups() for p in ps
        )
        y, c = n.run(x, s)
        assert torch.count_nonzero(y[:, 0, 0]) == 0
        if code not in "PX":
            a, d = n.split(c)
            torch.testing.assert_close(coeff(y, n.U), a, atol=1e-4, rtol=1e-4)
            assert ((d - n.mu) @ n.V).abs().max() < 1e-4
            z = n.render(a, d, n.joint.matrices(), condition=a.roll(1, 0))
            torch.testing.assert_close(coeff(z, n.U), a, atol=1e-4, rtol=1e-4)
            assert torch.equal(y, z) == (code == "H")
        opt = torch.optim.AdamW(n.parameters())
        advance(n, opt, price(y, x) + n.masked(*h), 0.0001)
        assert all(torch.isfinite(p).all() for p in n.parameters())


def test_units_and_amplitude():
    q = tape(10, 11)
    x, _, _, s = logprices(q)
    x1, _, _, s1 = logprices(5 * q)
    x2, _, _, s2 = logprices(q.square())
    torch.testing.assert_close(x, x1)
    torch.testing.assert_close(x, x2)
    torch.testing.assert_close(s, s1)
    torch.testing.assert_close(s * 2, s2)


def test_end_to_end_audit_and_measurement():
    from trial import audit
    from evaluate import assess
    from skeleton import ARMS

    for k in ARMS:
        torch.manual_seed(8)
        n = Study()
        n.prepare(k)
        g = audit(n, 30000)
        assert g["price"] > 0 and g["masked"] > 0
        with torch.no_grad():
            y = assess(n)
            assert y["residual_max"] < 1.0e-4
