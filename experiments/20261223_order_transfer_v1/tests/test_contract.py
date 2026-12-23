import numpy as np
import pytest
import torch
from src.market import compare, profile
from src.model import Writer
from src.audit import sample, losses
from src.paths import panel, general


@pytest.mark.parametrize("mode", ["address", "content"])
@pytest.mark.parametrize("n", [1, 8, 9, 40, 512])
def test_anchor_and_exact_equality(mode, n):
    m = Writer()
    p = general(8737, 2, n)
    z = m(p, mode)
    assert z.shape == (2, 4096) and not z[:, n * 8 :].any()
    length, a, full, blind = m.read(z.detach().clone())
    assert (length == n).all() and torch.equal(p[:, 0, 0], a.double())
    for i in range(len(p)):
        x, idx = p[i].flatten().sort()
        y = full[i, :n].flatten()[idx]
        assert (torch.sign(x.diff()) == torch.sign(y.diff())).all()
    if n <= 8:
        assert not blind.any()


@pytest.mark.parametrize("mode", ["address", "content"])
def test_guard(mode):
    m = Writer()
    p = general(83, 1, 40)
    p.requires_grad_(True)
    n, a, f, b = m.read(m(p, mode))
    for i in (4, 17, 35):
        g = torch.autograd.grad(b[0, i].sum(), p, retain_graph=True)[0]
        assert not g[:, i - 1 : i + 2].any()
        assert g[:, : i - 1].abs().max() > 0 and g[:, i + 2 :].abs().max() > 0
        moving = p.detach().clone()
        moving[:, i - 1 : i + 2] *= 1.1
        assert torch.equal(m.read(m(moving, mode))[3][0, i], b[0, i])


def test_all_lengths_from_one_state():
    m = Writer()
    row = (
        m(general(1071, 1, 512), "content")
        .detach()
        .expand(512, -1)
        .clone()
        .reshape(512, 512, 4, 2)
    )
    idx = torch.arange(512)
    row[idx[None, :] > idx[:, None]] = 0.0
    row[idx, idx, 0, 0] = 5000.0
    row[idx, idx, 0, 1] = 0.0
    assert torch.equal(m.read(row.flatten(1))[0], idx + 1)


def test_coupling():
    m = Writer()
    p, t = sample(871, 1)
    assert torch.equal(m(p, "plain"), m(p, "content"))
    assert torch.equal(
        m(p, "address").view(len(p), -1, 2)[:, :, 0],
        m(p, "content").view(len(p), -1, 2)[:, :, 0],
    )
    price, blind = losses(m, "content", p, t)
    dp = torch.autograd.grad(
        price, tuple(m.trunk.parameters()), retain_graph=True, allow_unused=True
    )
    assert not any(x is not None and x.abs().sum() > 0 for x in dp)
    db = torch.autograd.grad(
        blind, (m.encode_price.weight, m.decode_price.weight, m.trunk.both.weight)
    )
    assert all(x.abs().sum() > 0 for x in db)


def test_local_shift():
    m = Writer()
    x = torch.randn(2, 20, 4)
    y = torch.cat((torch.randn(2, 5, 4), x, torch.randn(2, 7, 4)), 1)
    torch.testing.assert_close(
        m.trunk.units(x), m.trunk.units(y)[:, 5:23], rtol=2e-5, atol=2e-6
    )


def test_profile_guard():
    p = np.arange(65)[None, :]
    q = p.copy()
    q[:, 31:34] = [0, 2000, -1]
    assert np.array_equal(profile(p)[:, :8], profile(q)[:, :8])
    assert not np.array_equal(profile(p)[:, 8:], profile(q)[:, 8:])


def test_exact_match_and_negative():
    x = np.zeros((6, 15), dtype=np.int64)
    x[:, 10] = [1, -1, -1, 1, -1, 1]
    x[:, 12] = [2, 0, 0, 2, 0, 0]
    x[:, 0] = [0, 0, 0, 1, 1, 2]
    test = compare(x, 10, True)
    assert test["matched"] == 5 and test["cells"] == 2 and test["above"]["delta"] == 1
    x[:, 9] = x[:, 10]
    assert not compare(x, 10, True)["supported"]
    assert compare(x, 10, False)["matched"] == 5


def test_matched_panels():
    data = [panel(817, 8, 40, c) for c in ("aligned", "far", "decoy", "absent")]
    p, t, s = data[0]
    for a, i, k in data[1:]:
        assert torch.equal(t, i) and torch.equal(s, k)
        j = torch.arange(len(t))
        assert torch.equal(p[j, t], a[j, i])
    for i in range(0, len(t), 4):
        j = t[i]
        x = p[i : i + 4]
        assert torch.equal(x[0, :j], x[1, :j]) and torch.equal(
            x[0, j + 1 :], x[2, j + 1 :]
        )
        assert torch.equal(x[0, j], x[3, j])
        assert (x[:, :j, 3].sort().values == x[0, :j, 3].sort().values).all()
        assert (x[:, j + 1 :, 3].sort().values == x[0, j + 1 :, 3].sort().values).all()


def test_flat_relocation():
    net = Writer()
    x = torch.zeros(1, 40, 4)
    x[0, 10, 2] = -1
    x[0, 11, 1] = 2
    y = x.roll(11, 1)
    a = net.trunk.scan(x, False)[:, -1]
    b = net.trunk.scan(y, False)[:, -1]
    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)


def test_arithmetic_axes():
    x = np.zeros((2, 65), dtype=np.int64)
    # Swap a zero and a positive increment on the same side, preserving every key.
    x[0, 2:] = 1
    x[1, 19:] = 1
    v = profile(x)
    assert (v[0, :6] == v[1, :6]).all()
    assert (v[0, 6:8] == [-1, -1]).all() and (v[1, 6:8] == [1, 1]).all()
