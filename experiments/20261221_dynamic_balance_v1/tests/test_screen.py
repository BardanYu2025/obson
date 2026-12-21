import copy
import numpy as np
import torch
from src.identity import CFG
from src.market import inputs
from src.matrix import Matrix
from src.execute import CPU, fast, attenuation
from src.train import update, loss
from src.policy import schedule
from src.score import assess, summarize
from src.judge import criteria


def test_optim():
    m = Matrix(117, CPU)
    b = inputs(671, 4, 84, "weak")
    for factor in (1.0, 0.125):
        for k, g in CFG["arms"].items():
            a = m.nets[k]
            net = copy.deepcopy(a)
            o = torch.optim.AdamW(net.parameters(), lr=CFG["lr"], foreach=False)
            aopt = torch.optim.AdamW(a.parameters(), lr=CFG["lr"], foreach=False)
            w = [0.3, 0.27, 0.07, 0.28, 0.08]
            row, _ = update(net, o, b, g, weights=w, atten=factor)
            v = fast(a, aopt, b, g, w, factor)
            assert v == row[:5]
            assert all(
                torch.equal(x, y) for x, y in zip(net.parameters(), a.parameters())
            )


def test_twin():
    b = inputs(12345, 8, 67, "noise", True)
    p = []
    net = Matrix(997, CPU).nets["D"]
    loss(net, b, (True, True), probe=p)
    a, z = p[3]
    assert torch.equal(a[:16], a[16:])
    assert torch.equal(z[:16, 0], -z[16:, 0]) and z[:, 0].abs().min() > 0
    assert torch.equal(z[:16, 1:], z[16:, 1:])
    assert torch.allclose(
        (a[:, 0] - z[:, 0]).square().mean(),
        a[:, 0].square().mean() + z[:, 0].square().mean(),
    )


def test_causal():
    w = CFG["weights"]
    v = dict(loss=np.ones(5), share=[0.01, 0.12, 0.07, 0.73, 0.07], skill=[0.5] * 5)
    a = schedule([v] * 6, w)
    b = schedule([v] * 3 + [dict(v, skill=[1] * 5, loss=np.arange(1, 6))] * 3, w)
    for f in ["pace", "skill", "fixed"]:
        assert a[f][:4] == b[f][:4]
    assert a["skill"][-1] != b["skill"][-1]
    assert attenuation("weak", 63) == 1 and attenuation("weak", 64) == 0.125
    assert all(attenuation(k, 66) == 1 for k in ("clean", "noise"))


def test_pressure():
    net = Matrix(999, CPU).nets["D"]
    b = inputs(1994, 8, 95, "weak")
    a = loss(net, b, (True, True))
    c = loss(net, b, (True, True), atten=0.125)
    assert a.equal(c)
    for u, v in zip(
        torch.autograd.grad(a[1], net.parts()[0]),
        torch.autograd.grad(c[1], net.parts()[0]),
    ):
        assert torch.equal(u, v * 8)


def test_support_and_criterion():
    net = Matrix(997, CPU).nets["D"]
    for scene in ("clean", "noise"):
        a = assess(net, scene)
        assert a.shape == (512, 28) and np.isfinite(summarize(a.sum(0))).all()
        if scene == "noise":
            assert summarize(a.sum(0))[4] >= 1 - 1e-6
    d = dict(fixed=np.ones((4, 8)), skill=np.ones((4, 8)))
    q = {k: np.ones((6, 5)) for k in ["clean", "noise"]}
    assert not criteria(d, d, d, q, "skill", np.ones(5), [0.01, 0.02], 1)["go"]
