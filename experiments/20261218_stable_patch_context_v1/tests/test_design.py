import torch
import numpy as np
import pytest
from src.artificial import cases, hidden, objectives
from src.encoder import Model, layout, pack, rotate
from src.market import regions, contrasts, qualify, assess
from src.screen import score


@pytest.mark.parametrize("n", [128, 251, 512, 513, 1024, 1537])
def test_addresses(n):
    phase = torch.arange(8)
    i, v = layout(n, phase)
    assert torch.equal(i[v], torch.arange(n).repeat(8))
    assert torch.equal(v.reshape(8, -1, 8).any(-1).sum(1), (phase + n + 7) // 8)
    x = torch.randn(8, n + 1, 4)
    old = pack(x[:, :-1], torch.zeros(8, n, dtype=torch.bool), phase)[0]
    new = pack(x[:, 1:], torch.zeros(8, n, dtype=torch.bool), (phase + 1) % 8)[0]
    for j in range(8):
        a = old[j].view(-1, 5)[j + 1 : j + n]
        b = new[j].view(-1, 5)[(j + 1) % 8 : (j + 1) % 8 + n - 1]
        torch.testing.assert_close(a, b)
        assert torch.equal((i[j, v[j]][1:] + j) % 8, (i[j, v[j]][:-1] + j + 1) % 8)
        assert ((i[j, v[j]][1:] % 8) == (i[j, v[j]][:-1] % 8)).sum() == 0


def test_real_analogue():
    x = np.random.default_rng(1).normal(size=(8, 512))
    y, l, r = regions(x)
    x[:, 224:288] *= -1
    yn, ln, rn = regions(x)
    assert np.array_equal(l, ln) and np.array_equal(r, rn) and not np.allclose(y, yn)
    p = np.array([1, 1, 2, 2] * 2)
    b = np.array([0] * 4 + [1] * 4)
    pair = qualify(p, b, np.arange(8), np.arange(8))
    v = contrasts(y[pair], l[pair], r[pair])
    assert np.allclose(
        v[0, 1], ((y[:2] - 0.75 * l[:2] - 0.25 * r[1::-1]) ** 2).sum(-1).mean()
    )
    assert assess(v, b[pair[:, 0]], p[pair[:, 0]])["effective"] == 2


def test_hidden_counterfactual():
    net = Model()
    tape, p, q, _ = cases(1024, 1, 0, True)
    a = tape[:, :1024]
    # Last half equal across opposite labels after masking. Both labels exist.
    m = hidden(a, q)
    clean = a.masked_fill(m[..., None], 0)
    assert torch.equal(clean[:4, 512:], clean[4:, 512:])
    assert (a[:4, q, 1] != a[4:, q, 1]).all()
    visible = clean[:, 128:448]
    index = visible[..., 3] == a[:, q - 1, 3, None]
    oracle = ((visible[..., 1] + visible[..., 2] - 2 * visible[..., 3]) * index).sum(1)
    assert torch.equal(oracle > 0, a[:, q, 1] + a[:, q, 2] > 2 * a[:, q, 3])
    m[:, 80:102] = True
    a.requires_grad_()
    h, z, l = net(a, m, p)
    for orig, alt in zip((h, z, l), net(a.masked_fill(m[..., None], 1.0e9), m, p)):
        torch.testing.assert_close(orig, alt, atol=0, rtol=0)
    loss = h[0, q - 1].square().mean()
    loss.backward()
    assert (
        not a.grad[m].any() and a.grad[0, :450].abs().sum() > 0 and not a.grad[1:].any()
    )
    torch.testing.assert_close(l[:4, q - 1], l[4:, q - 1])


def test_motion():
    x = torch.randn(2, 4, 12, 12)
    t = torch.arange(12).expand(2, -1)
    a = rotate(x, t)
    b = rotate(x, t + 31)
    torch.testing.assert_close(
        a @ a.transpose(-2, -1), b @ b.transpose(-2, -1), atol=1e-5, rtol=1e-5
    )


def test_all_tasks_and_decisions():
    net = Model()
    assert torch.linalg.matrix_rank(net.patch.weight) == 40
    parts = objectives(net, cases(128, 6, 54), True)
    for i in range(len(parts)):
        grad = torch.autograd.grad(parts[i], net.patch.weight, retain_graph=True)[0]
        assert torch.isfinite(grad).all() and grad.norm() > 0
    for stable in (False, True):
        report, rows, names = score(net, stable, 1024, 2, 1)
        assert rows.shape == (2, 8, len(names))
        assert report["local"] == report["short"] == report["short_root"] == 0.5
        assert abs(report["wrong"] + report["bar"] - 1) < 1e-6
