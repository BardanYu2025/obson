import torch
import pytest
from src.net import mass, cost, ceiling, components, factors, Model


@pytest.mark.parametrize("n", [16, 32, 512])
def test_weights(n):
    b = mass(n, False).double()
    w = mass(n, True).double()
    i = torch.arange(1, n + 1, dtype=torch.double)
    r = i[:, None]
    v = (r >= i) * (1 / r + 1 / (n + 1 - i) + 1 / (n - r + i)) / (3 * n)
    torch.testing.assert_close(v, b, atol=1e-10, rtol=2e-6)
    assert abs(float(w.sum()) - 1) < 1e-6
    for mask in [
        r >= i,
        r - i >= n - n // 8,
        (i > n - n // 8) & (i <= r),
        (r - i < n // 8) & (i <= r),
    ]:
        torch.testing.assert_close(
            (b * mask).sum(1), (w * mask).sum(1), atol=1e-10, rtol=1e-6
        )
    for j in range(n):
        torch.testing.assert_close(
            w[j, : j + 1], w[j, : j + 1].flip(0), atol=1e-10, rtol=1e-6
        )
    assert w[-1, : n // 8].std() == 0 and w[-1, 0] < b[-1, 0]
    assert torch.equal(w[: n - n // 8], b[: n - n // 8])


@pytest.mark.parametrize("R", [1.0, 1.01, 1.5, 4.5, 32.0])
def test_curve(R):
    u = torch.cat(
        [
            torch.logspace(-6, 6, 301, dtype=torch.double),
            torch.tensor([1.0, R]).double(),
        ]
    )
    x = torch.cat([u, -u]).requires_grad_()
    y = cost(x, R)
    a = x.abs()
    assert (y >= 0).all() and y.max() < ceiling(R)
    assert torch.equal(y[a <= 1], cost(x, None)[a <= 1])
    if R == 1:
        assert torch.equal(y, cost(x, None))
    g = torch.autograd.grad(y.sum(), x)[0]
    v = torch.where(
        a <= 1,
        1 / (1 + a) ** 2,
        torch.where(a <= R, 0.25 * torch.ones_like(a), 0.25 * ((1 + R) / (1 + a)) ** 2),
    )
    torch.testing.assert_close(g, x.sign() * v)
    assert (v + 1e-14 >= (1 + a) ** -2).all()
    assert torch.autograd.gradcheck(
        lambda v: cost(v, R),
        (torch.tensor([-0.1, 1.0, R, 500.0], requires_grad=True, dtype=torch.double),),
        atol=3e-6,
    )


@pytest.mark.parametrize(
    "flat,R", [(False, None), (True, None), (False, 8.0), (True, 8.0)]
)
def test_loss(flat, R):
    torch.manual_seed(92)
    n = 16
    model = Model(n, 16, 96)
    p = torch.randn(2, n, 4).sort(dim=2).values[:, :, [1, 3, 0, 2]].double() + 900
    x, q, a = factors(p, 4)
    w = mass(n, flat)

    def grad(chunk):
        model.zero_grad()
        total = 0
        for lo in range(0, n, chunk):
            z = model.encoder(x[:, : lo + chunk], a, lo)
            out = model.decoder(z.flatten(0, 1), True)
            price, length = components(out, z, q, a, lo, n, 4, w, R)
            scalar = price + 0.3 * length
            scalar.backward()
            total += float(scalar.detach())
        return total, torch.cat([v.grad.flatten() for v in model.parameters()])

    v, g = grad(n)
    y, h = grad(3)
    assert abs(v - y) < 1e-5 and (g - h).norm() / g.norm() < 2e-4


def test_missing():
    # Controlled inputs, only one valid output, two distinct gradient paths.
    n = 4
    z = torch.ones(1, n, n)
    q = torch.zeros(1, n, 4)
    a = torch.tensor([2.0])
    for R in (None, 12.0):
        score = torch.zeros(n, n)
        valid = (torch.arange(n)[None, :] == 0).expand(n, n)
        h = torch.full((n, n, 4), 9.0, requires_grad=True)
        b = torch.full((n, n, 4), -3.0, requires_grad=True)
        P, L = components((score, valid, h, b), z, q, a, 0, n, 4, mass(n, True), R)
        gh, gb = torch.autograd.grad(P, (h, b))
        assert not gh[:, 1:].any() and gh[:, 0].sum() > 0 and gb[-1, 1:].sum() < 0
        assert ceiling(R) + float(cost(torch.tensor(0.0), R)) > float(
            cost(torch.tensor(500.0), R)
        )
