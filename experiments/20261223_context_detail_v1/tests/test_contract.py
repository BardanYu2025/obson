import torch
import pytest
from src.model import Writer, read
from src.paths import panel, general
from src.audit import losses, sample


@pytest.mark.parametrize("n", [1, 2, 4, 5, 32, 512])
def test_length(n):
    p = general(92, 2, n)
    net = Writer()
    z = net(p, "joint")
    n1, a, _, b, _ = read(z.detach().clone())
    assert (
        z.shape == (2, 4096) and (n1 == n).all() and torch.equal(a.double(), p[:, 0, 0])
    )
    assert torch.count_nonzero(z[:, 8 * n :]) == 0
    if n < 5:
        assert not b.any()


def test_guard():
    net = Writer()
    p = general(818, 1, 32)
    p.requires_grad_(True)
    m = read(net(p, "joint"))[3][0]
    for i in (2, 11, 22, 29):
        g = torch.autograd.grad(m[i].sum(), p, retain_graph=True)[0]
        assert not g[:, i - 1 : i + 2].any()
        assert g[:, : i - 1].abs().max() > 0 and g[:, i + 2 :].abs().max() > 0


def test_changes_only():
    net = Writer()
    p, t, s = panel(884, 6, 40, "aligned")
    # No change at blind address when all three full candles change.
    j = torch.arange(len(p))
    a = read(net(p, "joint"))[3][j, t]
    for r in (-1, 0, 1):
        p[j, t + r] *= 1.5
    assert torch.equal(a, read(net(p, "joint"))[3][j, t])


def test_negative_control():
    net = Writer()
    p, t = sample(872, 19)
    price, blind = losses(net, "separate", p, t)
    grad = torch.autograd.grad(
        price, tuple(net.outside.parameters()), retain_graph=True
    )
    assert all(not g.any() for g in grad)
    assert any(
        g.any() for g in torch.autograd.grad(blind, tuple(net.outside.parameters()))
    )


def test_pairing():
    net = Writer()
    p, t, s = panel(884, 6, 40, "aligned")
    assert torch.equal(net(p, "full"), net(p, "joint"))
    for k in range(0, len(t), 4):
        rows = p[k : k + 4].clone()
        j = t[k]
        assert (t[k : k + 4] == j).all()
        assert torch.equal(rows[0, :j], rows[1, :j])
        assert torch.equal(rows[0, j + 1 :], rows[2, j + 1 :])
        assert torch.equal(rows[0, j], rows[3, j])
        assert torch.equal(
            rows[:, :, 3].sort().values[0], rows[:, :, 3].sort().values[3]
        )
        left = rows[:, :j, 3].sort().values
        right = rows[:, j + 1 :, 3].sort().values
        assert (left == left[:1]).all() and (right == right[:1]).all()


def test_zero_row():
    with pytest.raises(ValueError):
        read(torch.zeros(1, 4096))


def test_length_all():
    net = Writer()
    row = (
        net(general(1071, 1, 512), "joint")
        .detach()
        .expand(512, -1)
        .clone()
        .reshape(512, 512, 4, 2)
    )
    idx = torch.arange(512)
    row[idx[None, :] > idx[:, None]] = 0.0
    row[idx, idx, 0, 0] = 5000.0
    row[idx, idx, 0, 1] = 0.0
    assert torch.equal(read(row.flatten(1))[0], idx + 1)


def test_additive_ceiling():
    p, t, s = panel(120, 9, 40, "aligned")
    p[torch.arange(len(p)), t] = 0
    w = torch.linspace(-1, 1, 160, dtype=torch.float64)
    y = (p.log1p().flatten(1) @ w) * s
    assert y.reshape(-1, 4).sum(1).abs().max() < 1e-9
    assert not ((y > 0).reshape(-1, 4).all(1)).any() or y.abs().min() < 1e-9
