import pytest
import torch
import numpy as np
from src.body import Metric, Encoder, view, D
from src.signal import challenge, losses, clean, tape, select
from src.screen import assess, probe


@pytest.mark.parametrize("scale", [0.01, 1.0, 25.0])
def test_inverse_spectral_and_gradient(scale):
    t = Metric(31, 6).double()
    with torch.no_grad():
        t.u.mul_(scale)
    a = t.mult(torch.eye(31, dtype=torch.double))
    s = torch.linalg.svdvals(a)
    assert s.min() >= 1 - 1e-9 and s.max() <= 8.0 + 1e-9
    x = torch.randn(9, 31, dtype=torch.double, requires_grad=True)
    h = t.mult(t.mult(x), True)
    torch.testing.assert_close(h, x, atol=1e-10, rtol=0)
    dx, du = torch.autograd.grad(h.square().sum(), [x, t.u])
    torch.testing.assert_close(dx, 2 * x, atol=1e-9, rtol=0)
    assert du.norm() < 1.0e-8


def test_endpoints():
    a = tape(4, 99)
    x = clean(a[:, :512])
    m = select(len(x), 17)
    n = Encoder()
    z, alt = n.form(x, m, True)
    assert z.shape == (4, D)
    assert torch.equal(z, alt)
    other = x.masked_fill(~m[:, :, None], 10.0)
    prev_hidden = m[:, 1:] & ~m[:, :-1]
    other[:, 1:, 0][prev_hidden] = -99.0
    torch.testing.assert_close(view(x, m), view(other, m), rtol=0, atol=0)
    torch.testing.assert_close(z, n(other, m), rtol=0, atol=0)
    both = view(x, m)[:, :, 4] + view(x, ~m)[:, :, 4]
    assert both.min() == both.max() == 1


def test_stopped_and_live():
    net = Encoder()
    t = tape(6, 241)
    m = select(len(t), 241)
    a, b = losses(net, t, m, True), losses(net, t, m, False)
    torch.testing.assert_close(a, b, atol=0, rtol=0)
    w = net.write.weight
    g0, g1 = torch.autograd.grad(
        a[-1], [w, net.metric.u], retain_graph=True, allow_unused=True
    )
    assert (g0 is None or g0.norm() == 0) and g1.norm() > 0
    assert torch.autograd.grad(b[-1], w)[0].norm() > 0
    for v in a[:5]:
        grad = torch.autograd.grad(v, w, retain_graph=True)[0]
        assert grad.norm() > 0
    assert np.isfinite(probe(net, t, m, torch.ones(6))).all()


def test_post_storage():
    net = Encoder()
    x = tape(3, 111)
    a, r, t = assess(net, clean(x[:, :512]))
    _, u, v = assess(net, clean(x[:, 7:519]))
    assert torch.equal(t[:, 7:], v[:, :-7])
    assert torch.isfinite(a["fp16_read_mse"]).all()
    for k in ("trend", "power"):
        _, b, c = challenge(8, 9, k)
        torch.testing.assert_close(b.roll(256, 1), c, atol=0, rtol=0)
        torch.testing.assert_close(b.sort(1).values, c.sort(1).values, atol=0, rtol=0)


def test_affine_decoder():
    n = Encoder()
    z = torch.randn(5, D)
    a = torch.randn_like(z)
    torch.testing.assert_close(
        n.read(z) + n.read(a) - n.read(z * 0), n.read(z + a), atol=1e-5, rtol=1e-5
    )


@pytest.mark.parametrize("bend", [False, True])
def test_warp_and_grad(bend):
    net = Encoder().double()
    net.metric.bend = bend
    with torch.no_grad():
        net.metric.rotation.normal_(0, 0.2)
        net.metric.gain.normal_(0, 2.0)
    x = torch.randn(7, D, dtype=torch.double, requires_grad=True)
    z = net.metric.encode(x)
    h = net.invert(z)
    torch.testing.assert_close(h, x, rtol=1.0e-9, atol=1.0e-9)
    loss = (net.read(z) ** 2).mean()
    assert (
        max(v.abs().max() for v in torch.autograd.grad(loss, net.metric.parameters()))
        < 1.0e-9
    )
    gap = net.invert(z[1:] - z[:-1]) - (h[1:] - h[:-1])
    assert (gap.norm().item() > 0.01) == bend


def test_first_value():
    n = Encoder()
    x = tape(4, 711)
    m = select(4, 171)
    a = losses(n, x, m, True)
    n.metric.bend = True
    b = losses(n, x, m, True)
    torch.testing.assert_close(a, b, atol=0, rtol=0)
    g = torch.autograd.grad(b[-1], n.metric.gain)[0]
    assert torch.isfinite(g).all() and g.norm() > 0


def test_sign_symmetric_limit():
    q = torch.tensor([[1.0, 0.0], [-1.0, 0.0]])
    y = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    neg = torch.tensor([[0.0, 1.0], [0.0, 1.0]])
    w = torch.tensor([[2.0, 1.0], [1.0, 2.0]])

    def margin(a):
        return torch.cosine_similarity(a, y @ w) - torch.cosine_similarity(a, neg @ w)

    assert margin(q @ w).sum() == 0
    assert torch.allclose((torch.relu(q) + torch.relu(-q)), y)
