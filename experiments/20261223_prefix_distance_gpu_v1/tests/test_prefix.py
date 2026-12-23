"""Synthetic only. Literal loop, chunk equivalence, causal snapshots and replay."""

import math

import pytest
import torch
from src.cli import choose, mark
from src.data import schedule, signature
from src.identity import CFG
from src.inference import encode, read
from src.net import components, factors
from src.trace import bytes32
from src.train import advance, gradients, lr, start

torch.set_num_threads(1)
dev = torch.device("cpu")
arch = dict(n=9, width=12, dimension=48)


def synthetic(n=9):
    p = torch.arange(n * 2).reshape(2, n).double()
    c = 1345 + 2 * p.sin()
    return torch.stack((c - 0.2, c + 1, c - 0.6, c), 2)


def test_causality_scale_and_independent_bytes():
    m, _ = start(13, dev, arch)
    x = synthetic()
    f, _, a = factors(x, 2.0)
    f.requires_grad_()
    full = m.encoder(f, a)
    g = torch.autograd.grad(full[:, :4].sum(), f)[0]
    assert torch.count_nonzero(g[:, 4:]) == 0 and torch.count_nonzero(g[:, :4]) > 0
    changed = x.clone()
    changed[:, 4:] *= 1.2
    f2, _, _ = factors(changed, 2.0)
    torch.testing.assert_close(full[:, :4], m.encoder(f2, a)[:, :4], atol=0, rtol=0)
    for n in range(1, m.n + 1):
        z = encode(m, x[:, :n], 2.0)
        torch.testing.assert_close(z, full[:, n - 1], rtol=3e-5, atol=2e-4)
        w = torch.from_numpy(bytes32(z))
        y, k = read(m, w, 2.0)
        p, j = read(m, encode(m, 2 * x[:, :n], 2.0), 2.0)
        torch.testing.assert_close(k, j)
        torch.testing.assert_close(2 * y, p, equal_nan=True)
        assert torch.equal(y.isfinite().all(2).sum(1), k)
        assert (
            y[:, :, 1][y[:, :, 1].isfinite()] >= y.amax(2)[y[:, :, 1].isfinite()]
        ).all()
    with pytest.raises(ValueError):
        read(m, torch.zeros_like(z), 2.0)
    with pytest.raises(ValueError):
        encode(m, -x, 2.0)


@pytest.mark.parametrize("arm", ["original", "distance"])
def test_literal_triangular_loss_and_forced_short(arm):
    net, _ = start(11, dev, arch)
    f, q, a = factors(synthetic(), 5.0)
    z = net.encoder(f, a)
    score, _, hard, backup = net.decoder(z.flatten(0, 1), True)
    b, n = z.shape[:2]
    last = torch.arange(b * n) % 3 + 1
    keep = torch.arange(n)[None, :] < last[:, None]
    hard = hard.detach().requires_grad_()
    backup = backup.detach().requires_grad_()
    P, L = components((score, keep, hard, backup), z, q, a, 0, n, 5.0, arm)
    w = cost = ce = 0
    for h in range(b):
        for t in range(n):
            row = h * n + t
            ce -= score[row].log_softmax(0)[t] / (b * n)
            for i in range(t + 1):
                age = t - i
                seen = keep[row, age]
                y = hard if seen else backup
                err = (
                    y[row, age]
                    + torch.log(z[h, t].norm().double() / a[h]).float() * 2000
                    - q[h, i]
                )
                terms = (err.abs() / (1 + err.abs()) + int(not seen)).sum()
                if i:
                    ok = keep[row, age + 1]
                    y = hard if ok else backup
                    delta = (
                        (y[row, age, 3] - q[h, i, 3])
                        - (y[row, age + 1, 3] - q[h, i - 1, 3])
                    ).abs()
                    terms += delta / (1 + delta) + int(not ok)
                weight = (1 / (t + 1) + 1 / (n - i)) / (2 * b * n)
                if arm == "distance":
                    weight = (2 * weight + 1 / (n * b * (n - age))) / 3
                w += weight
                cost += terms * weight / (4 + int(i > 0))
    assert abs(w - 1) < 1e-12
    torch.testing.assert_close(P, cost)
    torch.testing.assert_close(L, ce)
    gp, gb = torch.autograd.grad(P, (hard, backup))
    assert (gp[~keep] == 0).all() and (gb[~keep].abs().sum() > 0)
    assert (gb[keep][:, :3] == 0).all()


@pytest.mark.parametrize("arm", ["original", "distance"])
def test_chunks_and_actual_step(arm):
    net, opt = start(14, dev, arch)
    x = synthetic()

    def calc(c):
        val, a = gradients(net, x, 5.0, c, 0.23, True, arm)
        assert a["rows"] == 9 and a["row_min"] > 0
        return torch.tensor(val), torch.cat([p.grad.ravel() for p in net.parameters()])

    # Structural equality in double precision. Separately enforce the CUDA relative-norm contract in FP32.
    net.double()
    full = calc(9)
    for c in (1, 4, 5):
        torch.testing.assert_close(full, calc(c), atol=1e-11, rtol=1e-10)
    net.float()
    loss, g = calc(9)
    for c in (1, 4, 5):
        values, v = calc(c)
        torch.testing.assert_close(values, loss, atol=2e-5, rtol=2e-5)
        assert (v - g).norm() / g.norm() < 0.002
    info = advance(net, opt, x, 5.0, 4, 0.23, 1, 100, True, arm)["audit"]
    a, b, c = info["price_length_weighted_joint_dot_step"]
    assert math.isclose(a + b, c, rel_tol=1e-4, abs_tol=1e-8)


def test_budget_orders():
    for t in (0.1, 2.0, 5.0, 100.0):
        assert choose(t, 600)[0] == 39681
    steps = 39681
    assert abs(lr(steps, steps) - CFG["floor"]) < 1e-10
    assert sum(mark(i, steps) for i in range(1, steps + 1)) == 10
    assert mark(8192, steps) and mark(steps, steps)
    for seed in CFG["seeds"]:
        a = schedule(39681, seed)
        assert signature(a) == CFG["schedule_sha"][str(seed)]
        assert a.shape == (39681, 4)
        assert (a == schedule(39681, seed)).all()
        for row in a.reshape(4, 39681):
            assert sorted(row) == list(range(39681))
    assert not (schedule(39681, 381) == schedule(39681, 382)).all()


def test_published_width_forward():
    m, _ = start(381, dev)
    assert [
        sum(p.numel() for p in sub.parameters()) for sub in (m.encoder, m.decoder)
    ] == [862464, 676487]
    z = encode(m, synthetic(512)[:1], 4.0)
    assert z.shape == (1, 4096) and z.element_size() == 4
    y, k = read(m, z, 4.0)
    assert y.shape == (1, 512, 4) and 1 <= k.item() <= 512
