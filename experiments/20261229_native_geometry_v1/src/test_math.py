from geometry import contrast, orbit, loss, signed_margin, flip, shape
from artificial import walk, Axis
import torch


def test_flip():
    x = walk(80, 17)
    assert torch.equal(flip(flip(x)), x)
    u = orbit(x, 12)
    assert torch.equal(u[:, 0], x)
    assert torch.equal(u[:, :, :20], x[:, None, :20].expand(-1, 4, -1, -1))
    assert torch.equal(u[:, :, -1, 3], x[:, None, -1, 3].expand(-1, 4))
    assert (
        (u[:, :, :, 1] >= u[:, :, :, [0, 3]].amax(-1))
        & (u[:, :, :, 2] <= u[:, :, :, [0, 3]].amin(-1))
    ).all()
    s = (u[:, :, :, 1] - u[:, :, :, 2]).sort(-1).values
    g = (u[:, :, 1:, 0] - u[:, :, :-1, 3]).abs().sort(-1).values
    for v in [s, g]:
        assert torch.equal(v[:, 0:1].expand_as(v), v)
    assert contrast(u.flatten(2)).abs().max() == 0
    q = shape(x, 12, "bow").prod(-1)
    d = shape(u.flatten(0, 1), 12, "bow").prod(-1).view(-1, 4)
    assert torch.equal(d, q[:, None] * torch.tensor([1, -1, -1, 1]))


def test_shortcut():
    torch.manual_seed(33)
    x = torch.randn(7, 2, 1, 10, dtype=torch.double)
    y = torch.randn(7, 1, 2, 10, dtype=torch.double)
    v = (x + y).reshape(7, 4, 10)
    a = torch.randn_like(v)
    assert contrast(v).norm() < 1e-12
    assert signed_margin(v, a).mean(-1).abs().max() < 1e-12
    parity = torch.tensor([1.0, -1.0, -1.0, 1.0]).view(1, 4, 1)
    assert (signed_margin(parity, parity) > 0).all()


def test_backward():
    torch.manual_seed(88)
    layer = Axis(17).double()
    v = torch.randn(12, 2, 4, 17, dtype=torch.double)
    m = layer.matrices()
    x = layer.write(v, m)
    torch.testing.assert_close(layer.restore(x, m), v)
    for arm in ("joint", "separate", "mismatch"):
        g = torch.autograd.grad(
            loss(x, arm), tuple(layer.parameters()), retain_graph=True
        )
        assert all(w.norm() > 0 and torch.isfinite(w).all() for w in g)
    assert torch.autograd.gradcheck(
        lambda z: loss(z, "joint"), (v[:2, :, :, :3].contiguous().requires_grad_(),)
    )
