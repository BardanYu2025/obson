import numpy as np
import torch
import pytest
from src.model import Model
from src.audit import integer, verify, slide
from src.grid import codes, restore, pack, unpack, move
from src.artificial import tape
from src.batch import batches, obscure, make
from src.task import loss
from src.evaluate import challenge, evaluate, sample
from src.market import grade, observe
from src.address import exact, W


def learned():
    torch.manual_seed(912)
    m = Model()
    with torch.no_grad():
        for layer in [m.f, m.g]:
            layer.weight.normal_()
            layer.bias.uniform_(-1, 1)
    return m


def test_price():
    rng = np.random.default_rng(7)
    c = 1e5 + rng.normal(0, 20, (4, 520)).cumsum(1)
    p = np.stack((c - 1, c + 3, c - 2, c), -1)
    q, b = codes(p[:, :512])
    assert np.max(abs(restore(q, b) / 100 - p[:, :512])) < 0.00501
    a, r = move(q, b)
    assert np.array_equal(restore(a, r)[:, :511], restore(q, b)[:, 1:])
    obs, score = observe(p)
    assert obs.shape == (4, 14) and score.shape == (2, 6)


def test_bytes():
    q = np.arange(-1024, 1024, dtype=np.int64)
    q[:5] = [-8388608, 8388607, -1024, -1023, 1024]
    b = pack(q)
    assert len(b) == 2816 + 4 * 3
    assert np.array_equal(q, unpack(b).flatten())
    with pytest.raises(ValueError):
        unpack(b[:-1])
    with pytest.raises(ValueError):
        pack(q * 2)


def test_diff():
    q = make(tape(6, 180))
    n = learned()
    old = q[:, :512]
    new = slide(old)
    new[:, -1] = q[:, 512]
    assert len(verify(n, old, new)) == 6
    assert torch.equal(n.inverse(n(old)), old)


def test_literal():
    n = learned()
    q = torch.zeros(2, 513, 4)
    q[:, :, 0] = torch.tensor([50, -50])[:, None]
    assert (n(q[:, 1:]) - n(q[:, :512]) == 0).all()
    assert torch.equal((n(q[:, 1:]) - n(slide(q[:, :512])))[:, -1], q[:, -1])


def test_exact_changes_all_prefixes():
    n = learned()
    q = make(tape(2, 7))[:, :512]
    z, h, y = n(q, True)
    prefix = n.prefix(h, y, q[:, :, 2:])
    for length in range(2, 513):
        a = q[:, :length].clone()
        f = n(a)
        a[:, -1] = 0
        assert torch.equal((f - n(a))[:, -2], prefix[:, length - 2])
    assert torch.equal(n.inverse(z), q)


def test_masks_do_not_leak():
    q, masked, m, _ = next(batches(103))
    d = q.clone()
    d[~m] += 19
    reset = m[:, 1:] & ~m[:, :-1]
    d[:, 1:, :2] += reset[:, :, None] * 36
    assert torch.equal(obscure(d, m), masked)


def test_gradients():
    b = next(batches(104))
    n = learned()
    terms = [loss(n, b, i) for i in range(3)]
    assert torch.equal(terms[0], terms[1]) and torch.equal(terms[0], terms[2])
    for i, t in enumerate(terms):
        for k, item in enumerate(t.unbind()):
            gs = torch.autograd.grad(
                item, n.parts()[0], retain_graph=True, allow_unused=True
            )
            assert any(g is not None and g.abs().sum() > 0 for g in gs) == (
                k == 0 or (k < 3 and i > 0) or i == 2
            )


def test_paired():
    n = learned()
    q = challenge(8, "sign", 9245)
    assert torch.equal(q[::2, -9:-1], q[1::2, -9:-1])
    assert torch.equal(q[::2, :-1].sort(1).values, q[1::2, :-1].sort(1).values)
    z, h, y = n(q, True)
    real, alt = n.scores(z[:, :, 2:], h, y)
    for i in (32, 264, 511):
        p = q.clone()
        p[:, i] = q[torch.arange(len(q)) ^ 1, i]
        assert torch.allclose(
            alt[:, i - 32], n.score(n(p)[:, i - 1, 2:] / 128).flatten(), atol=1e-6
        )
    a = torch.rand(16, 480)
    e = torch.rand(16, 480)
    assert (
        (a + e - a - e[torch.arange(16) ^ 1]).reshape(8, 2, -1).sum(1).abs() < 1e-6
    ).all()


def test_blind_spot():
    n = learned()
    q = make(tape(4, 20))[:, :512]
    x = q.clone()
    x[:, 400:448] = q[:, 400:448].roll(24, 1)
    a, b = n(q), n(x)
    assert not torch.equal(a, b)
    assert torch.equal(a[:, -2, 2:], b[:, -2, 2:])


def test_calendar():
    t = np.r_[np.arange(525), W + np.arange(525)]
    i, j = exact(t, W)
    assert len(i) == 6 and np.all(j - i == 525)
    t = np.delete(t, 845)
    assert not len(exact(t, W)[0])
    assert (grade(np.zeros((2, 2, 512)))[:, [0, 1, 3, 4]] == 0.5).all()


def test_screen():
    out = evaluate(learned(), sample(16), True)
    assert len(out["linear_size"]) == 16 and np.isfinite(out["delta_mse"]).all()


def test_integer_extremes():
    q = torch.randint(-(2**22) + 1, 2**22, (3, 512, 4)).float()
    n = learned()
    assert torch.equal(n.inverse(n(q)), q)
    assert np.array_equal(integer(n, q.numpy()), n(q).detach().numpy())
