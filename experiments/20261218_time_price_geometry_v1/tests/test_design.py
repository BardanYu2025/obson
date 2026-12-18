import torch
import math
from src.geometry import Net, bias, coords, rotation, objective
from src.paths import batch, order, binding
from src.screen import turns, retrieval, probe, eval_one, rng


def test_invariance():
    torch.manual_seed(201)
    q, m = batch(128, 4, rng(41))
    m = m.clone()
    x = q[:, 1:]
    # arbitrary injections including reference O and all hidden prices
    m[:, 0] = False
    m[:, 1] = True
    h = x.clone()
    h[~m] = 1e5
    net = Net()
    for arm in ("time", "kernel", "rotation"):
        y = net(x, m, arm)
        assert torch.equal(y, net(h, m, arm))
        assert torch.allclose(y, net(x + 3, m, arm, offset=9), atol=0.002, rtol=0.001)
        for t in objective(net, arm, q, m):
            grad = torch.autograd.grad(t, net.input.weight, retain_graph=True)[0]
            assert torch.isfinite(grad).all() and grad.norm() > 0


def test_distance():
    p = torch.tensor([[0.0, 1.5, 3 * math.pi]], dtype=torch.float64)
    valid = torch.ones_like(p, dtype=torch.bool)
    r = bias(p, valid, "rotation")
    g = bias(p, valid, "kernel")
    assert r[0, 2, 0, 2] > r[0, 2, 0, 1] and g[0, 2, 0, 2] < g[0, 2, 0, 1]
    for s, i in [(1.5, 2), (6.0, 3)]:
        logits = (p.T @ p - 0.5 * p**2) / s**2
        assert torch.allclose(g[0, i].softmax(1), logits.softmax(1))
    t = torch.randn(4, 32, 6, dtype=torch.float64)
    a = torch.randn(4, 32, 12, dtype=torch.float64)
    b = torch.randn_like(a)
    assert torch.allclose(
        (rotation(a, t) * rotation(b, t + 0.1)).sum(-1),
        (a * rotation(b, torch.tensor(0.1, dtype=torch.float64))).sum(-1),
    )


def test_pairs():
    a, b = order(512, 4, rng(2))
    assert torch.equal(a[:4, -128:], a[4:, -128:])
    assert torch.equal(a[:4].sort(1).values, a[4:].sort(1).values)
    assert torch.all(retrieval(a[:, -1], b[:, -1]) == 0.5)
    q = binding(512, 32, rng(3)).view(32, 4, 512, 4)
    assert torch.equal(q[:, 0, -128:], q[:, 1, -128:])
    assert torch.equal(q[:, 0, :384], q[:, 2, :384])
    score = probe(q[:, :, -1].reshape(-1, 4))
    assert score[0].mean() == 0.5 and score[1].mean() == 0.5
    assert torch.equal(
        turns(torch.tensor([[1.0, 3.0, 1.0, 1.0, 0.0, 1.0]])),
        torch.tensor([[1.0, 0.0, 0.0, -1.0]]),
    )


def test_readback():
    for k in ("time", "kernel", "rotation"):
        m = Net()
        for n in (128, 512):
            result, values = eval_one(m, k, n, 4)
            assert result["last_only"] == 0.5 and result["residual_max"] < 1e-4
            assert values["learn_recall"].shape == (4,)
            x, _ = batch(n, 4, rng(1))
            x = x[:, 1:]
            assert (
                coords(x, torch.ones(x.shape[:2], dtype=torch.bool))[0].shape == x.shape
            )
