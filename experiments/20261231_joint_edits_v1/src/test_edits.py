import torch
import numpy as np
from model import relative, Model
from edits import (
    SIGNS,
    W,
    order,
    level,
    reverse,
    pairs,
    orbit,
    sources,
    episodes,
    coeff,
    retrieval,
    measures,
    objective,
)
from market import select, chronology
from trial import losses


def test_stable():
    u = sources(16, 55)
    v = orbit(u)
    assert torch.equal(reverse(reverse(u)), u)
    assert torch.equal(order(reverse(u)), -order(u))
    assert torch.equal(level(reverse(u)), -level(u))
    assert torch.equal(order(v.reshape(16, 16, 4, 8, 4)), SIGNS * order(u)[:, None])
    x, _, a, s = relative(v, torch.full((len(v),), 32))
    assert (s.reshape(-1, 16).std(-1) == 0).all() and a.unique().numel() == 1
    assert coeff(x.double().flatten(1))[0].abs().max() < 1e-9
    assert torch.equal(W.T @ W, 16 * torch.eye(6, dtype=torch.long))


def test_exact_spoof():
    u = sources(10, 71)
    v = orbit(u)
    path = (v - 1000).flatten(1)
    a = coeff(path)[1]
    for fn in (level, order):
        fake = (a / 9).sqrt()[:, None, None] * pairs(fn(u))[:, None] * W
        c = torch.cat((path, fake.flatten(0, 1)), 1)
        h, e = measures(c)
        assert torch.allclose(e, torch.full_like(e, 0.4))
        assert objective(h, "shared", None, 0) < 1e-19
        assert torch.equal(c[:, :128], path)
    assert (pairs(level(u)) != pairs(order(u))).any()
    # The six readings of one arbitrary count statistic are collinear.
    count = (SIGNS * order(u)[:, None]).sum(-1).square().reshape(-1, 1).double()
    g = measures(count)[0]
    assert objective(g, "shared", None, 0) >= 5 / 6 - 1e-8
    assert torch.linalg.matrix_rank(g).max() == 1


def test_quiz():
    for fn in (order, level):
        v = episodes(16, 1200, fn)
        assert v.flatten(1).unique(dim=0).shape[0] == len(v)
        score = retrieval(pairs(fn(v.reshape(-1, 4, 8, 4))))
        assert min(score["switch"], score["opposite"], score["both"]) == 1
        assert abs(retrieval(torch.ones(len(v), 3))["avg"] - 1 / 3) < 1e-10


def test_slots():
    t = np.arange(512)
    x = np.full((512, 4), 100)
    x[::128, 1] = 110
    x[6::128, 2] = 90
    assert np.array_equal(select(t, x)[1], np.arange(4) * 128)
    t[4:] += 10
    assert len(select(t, x)[1]) == 3
    x[7, 1] = 110
    assert chronology(x[:8][None])[0] == 0


def test_toy_gradients():
    torch.manual_seed(13)
    net = Model()
    p, r = losses(net, 3500, "shared")
    enc, dec = net.groups()
    h = torch.autograd.grad(r, enc + dec, allow_unused=True, retain_graph=True)
    assert all(v is None for v in h[len(enc) :])
    assert all(torch.isfinite(v).all() for v in h if v is not None)
    assert sum(float(v.norm()) for v in h if v is not None) > 0
    (p + 0.1 * r).backward()
    assert all(torch.isfinite(v.grad).all() for v in dec)
