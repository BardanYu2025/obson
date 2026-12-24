import itertools
import torch
from src.scenes import panel, stream, paired
from src.order import Writer, masses, pool, scan, paired_loss
from src.study import models, optimizer, fit, predict, digest
from src.write import store, observe, quote
from src.identity import CFG


def test_exact_sorted_draws():
    w = torch.tensor([[0.2, 0.3, 0.5]], dtype=torch.double)
    tab = torch.zeros(3, 4, dtype=torch.double)
    for ids in itertools.product(range(3), repeat=4):
        prob = w[0, list(ids)].prod()
        for rank, idx in enumerate(sorted(ids)):
            tab[idx, rank] += prob
    torch.testing.assert_close(masses(w, 4)[0], tab)
    torch.testing.assert_close(masses(w, 4).mean(2), w)
    torch.testing.assert_close(
        masses(w, 4).sum(1), torch.ones(1, 4, dtype=torch.double)
    )
    assert torch.autograd.gradcheck(
        lambda s: masses(s.softmax(1), 4), w.requires_grad_()
    )


def test_clocks():
    w = torch.ones(1, 5) / 5
    v = torch.arange(5).view(1, 5).float()
    torch.testing.assert_close(pool(w, v, True), pool(w, v, False))
    w = torch.tensor([[0.2, 0.3, 0.5]], dtype=torch.double)
    v = torch.tensor([[1.0, -1.0, 2.0]], dtype=torch.double)
    ref = pool(w, v, True)
    torch.testing.assert_close(
        ref,
        pool(
            torch.tensor([[0.0, 0.2, 0.1, 0.2, 0.5]], dtype=torch.double),
            torch.tensor([[99.0, 1.0, -1.0, -1.0, 2.0]], dtype=torch.double),
            True,
        ),
    )
    torch.testing.assert_close(ref.flip(1), pool(w.flip(1), v.flip(1), True))


def test_symmetry():
    c = torch.randn(7, 512, generator=stream(777))
    for ordered in (True, False):
        q = Writer(ordered)
        a, b = q(c), q(-c)
        assert torch.equal(a[:, :8], -b[:, :8]) and torch.equal(a[:, 8], b[:, 8])
        assert q(c * 0).abs().max() == 0
        torch.testing.assert_close(q(c.flip(1))[:, :8], a[:, :8].flip(1))


def test_exposure():
    for name in CFG["panels"]:
        x, s, starts, w = panel(stream(9), 5, name)
        assert x.shape == (20, 512, 4)
        assert torch.equal(s[:4], torch.tensor([[-1, -1], [-1, 1], [1, -1], [1, 1]]))
        assert (x[:, 0, 0] == 0).all() and (x[:, -1, 3] == 0).all()
        assert (x[:, 1:, 0] == x[:, :-1, 3]).all()
        assert (starts[:, 0] + 2 * w[:, 0] < starts[:, 1]).all()
        if name == "move":
            assert (starts[:, 1] + 2 * w[:, 1] < 256).all()
        c = x.view(5, 4, 512, 4)[:, :, :, 3]
        torch.testing.assert_close(c[:, 0] + c[:, 3], c[:, 1] + c[:, 2])
    for x, y in zip(paired(stream(21), 8), paired(stream(21), 8)):
        assert torch.equal(x, y)


def test_scan():
    t = torch.tensor(list(itertools.product((-1.0, 0.0, 1.0), repeat=5)))
    scores = {}
    for a, b in itertools.product((-1, 1), repeat=2):
        scores[a, b] = torch.stack(
            [
                a * t[:, :i].sum(1)
                - a * t[:, i:j].sum(1)
                + b * t[:, j:k].sum(1)
                - b * t[:, k:].sum(1)
                for i, j, k in itertools.combinations_with_replacement(range(6), 3)
            ]
        ).amax(0)
    target = torch.maximum(scores[1, 1], scores[-1, -1]) - torch.maximum(
        scores[1, -1], scores[-1, 1]
    )
    assert torch.equal(target, scan(t))


def test_price():
    z = torch.randn(4, 4096)
    z[:, 0] = 512
    d = torch.randn(9, 4)
    w = dict(
        first=torch.randn(6, 3),
        d=d,
        basis=torch.linalg.qr(d[:8].double(), mode="complete").Q,
    )
    f = torch.randn(4, 9)
    a, b = observe(store(z, w, f), w)
    assert torch.equal(a, f) and torch.equal(observe(store(z, w, -f), w)[1], b)
    torch.testing.assert_close(quote(b, w), quote(z, w))


def test_paired_step():
    ms = models(874)
    init = digest(ms["initial"])
    assert all(digest(m) == init for m in ms.values())
    x, y, other = paired(stream(549), 8)
    opt = optimizer(ms)
    for k, m in ms.items():
        if k.startswith("initial"):
            continue
        f = m(torch.cat([x, other if k.startswith("shared") else y]))
        paired_loss(f[:, -1]).backward()
        for p in m.parameters():
            assert p.grad.norm() > 0
    opt.step()
    assert len({digest(m) for m in ms.values()}) == 5
    assert digest(ms["initial"]) == digest(ms["initial_clock"]) == init


def test_read():
    q = torch.randn(64, 9)
    s = torch.sign(q[:, :2])
    q[:, 8] = s.prod(1)
    f = fit(q, s)
    a, b = predict(q, f)
    torch.testing.assert_close(b, s.prod(1).double())
    q[:, :8] *= 0
    assert torch.equal(predict(q, f)[1], b)
