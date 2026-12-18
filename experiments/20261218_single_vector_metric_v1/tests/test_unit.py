import pytest
import torch
import numpy as np
from src.body import Metric, Encoder, view, D
from src.signal import challenge, losses, clean, tape, select
from src.screen import assess, probe
from src.panel import bars, spectrum, fixed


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


def test_rank_floor():
    x = np.random.default_rng(83).normal(size=(150, 136))
    y = x - x.mean(0)
    s = np.linalg.svd(y, compute_uv=False)
    np.testing.assert_allclose(
        spectrum(x)["tail"]["128"], (s[128:] ** 2).sum() / (s**2).sum()
    )


def test_local_price():
    o = np.array([[[10, 13, 9, 11], [12, 14, 11, 13], [12, 12, 10, 10]]])
    y, x = bars(o)
    c = x[:, :, 0].cumsum(1)
    a = c + x[:, :, 1]
    np.testing.assert_allclose(
        np.stack(
            [a, np.maximum(a, c) + x[:, :, 2], np.minimum(a, c) - x[:, :, 3], c], -1
        ),
        y,
        atol=1e-10,
    )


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
    assert torch.isfinite(torch.from_numpy(fixed(x.numpy()))).all()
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
