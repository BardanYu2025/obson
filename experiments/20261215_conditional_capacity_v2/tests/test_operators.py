import torch
import numpy as np
from src.operator import interval, read, V, A, K, D
from src.prototype import fake, Separated, FixedRead, Read


def test_fixed_basis_has_the_claimed_geometry():
    np.testing.assert_allclose(V @ V.T, np.eye(2), atol=1e-12)
    np.testing.assert_allclose(A @ D, np.eye(2), atol=1e-12)
    p = V.T @ V
    np.testing.assert_allclose(p @ p, p, atol=1e-12)
    assert np.linalg.norm(K - K @ p) < np.linalg.norm(K * 0.5)


def test_mechanism_without_label_input():
    x = fake(torch.Generator().manual_seed(18), 10)
    a = interval(x.double().numpy())
    net = Separated(True)
    z = net(x)
    assert z.nbytes == len(x) * 512
    np.testing.assert_allclose(a, z.float().detach().numpy(), atol=0.002, rtol=0.002)
    y, price = read(a, 163, 272, 7, 13)
    reader = FixedRead()
    r = reader(z, 163, 272, 7)[0]
    h = reader(z, 163, 272, 13)[1]
    np.testing.assert_allclose(
        y, r.detach().numpy() * (109 * 7) ** 0.5, rtol=0.005, atol=0.06
    )
    np.testing.assert_allclose(price, h.detach().numpy(), rtol=0.005, atol=0.002)


def test_gradient_separation_and_position():
    x = fake(torch.Generator().manual_seed(242), 6)
    for base in (True, False):
        enc = Separated(base)
        head = FixedRead() if base else Read()
        if not base:
            head.split = True
        z = enc(x)
        m, p = head(z, 403, 512, 8)
        s, h0 = head(z, 163, 272, 8)
        assert not torch.equal(m, s) and not torch.equal(p, h0)
        a, b = [
            torch.autograd.grad(obj.sum(), enc.skip.weight, retain_graph=True)[0]
            for obj in [m, p]
        ]
        assert a[:4].abs().sum() > 0 and a[4:].count_nonzero() == 0
        assert b[4:].abs().sum() > 0 and b[:4].count_nonzero() == 0
        assert torch.isfinite(a + b).all()
