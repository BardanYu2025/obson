import torch
import numpy as np
import torch.nn.functional as F
from model import Model, N, relative
from trial import questions, batches, redraw, live, losses, stats, resize, similarity
from market import kernels


def test_identity():
    q = next(batches(128, 1))
    m = Model()
    x = live(m, q, "plain")[0]
    for mode in ["content", "scale"]:
        assert torch.equal(live(m, q, mode)[0], x)
    z = m.record(q, torch.full((len(q),), N), m.joint.matrices(), "scale")
    assert torch.equal(z[:, 3:], x)
    assert torch.isfinite(m.recover(z, m.joint.matrices())).all()


def test_zoom():
    q = next(batches(2, 1))
    t = resize(q, np.full(len(q), 4.0))
    n = torch.full((len(q),), N)
    a, _, _, s = relative(q, n)
    b, _, _, r = relative(t, n)
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(s * 4, r)
    m = Model()
    with torch.no_grad():
        m.encoder[0].router[:, -1].fill_(1)
        torch.testing.assert_close(live(m, q, "content")[0], live(m, t, "content")[0])
        assert not torch.allclose(live(m, q, "scale")[0], live(m, t, "scale")[0])


def test_disjoint():
    q = torch.arange(N).view(1, N, 1).repeat(12, 1, 4)
    for k in (2, 4):
        a, b = redraw(q, k, np.random.default_rng(5))
        assert ((a != b) & (a // k == q // k) & (b // k == q // k)).all()


def test_independent():
    m = Model()
    q = next(batches(7, 1))
    p, pull, h = losses(m, q, "scale", "on")
    q[24:] *= torch.linspace(1.1, 1.2, N)[None, :, None]
    assert torch.equal(p, losses(m, q, "scale", "on")[0])
    (pull + h).backward()
    assert m.encoder[0].router.grad.abs().sum() > 0
    assert all(p.grad is None for p in m.reader.parameters())


def test_candidate():
    q, zoomed, hard = questions(200)
    assert len(q) == len(zoomed) == 1200 and hard.sum() > 0
    u, v = torch.eye(2)[:, None].repeat(1, 200, 1)
    truth = torch.cat([u, v] * 3)
    assert stats(truth, hard)["all"] == 1
    assert stats(torch.cat([u, v] + [u] * 4), hard)["switch"] == 0
    assert stats(torch.cat([u, v, v, u, v, u]), hard)["single"] == 0


def test_kernel():
    u = F.normalize(torch.randn(9, 4, dtype=torch.float64))
    v = torch.einsum("bi,bj,bk->bijk", u, u, u).flatten(1)
    torch.testing.assert_close(v @ v.T, (u @ u.T) ** 3)
    assert torch.equal((v @ v.T).argsort(), (u @ u.T).argsort())
    q = np.exp(np.random.default_rng(7).normal(size=(24, 512, 4)))
    q[:, :, 1] = q.max(2)
    q[:, :, 2] = q.min(2)
    for short in [True, False]:
        assert np.isfinite(kernels(q, 2, np.random.default_rng(2), short)).all()


def test_perfect_shortcut():
    x = torch.eye(24)
    total = similarity(torch.cat([x, x, x]), False)
    assert sum(total) == 0
    assert sum(similarity(torch.cat([x, x, x]), True)) > 0
