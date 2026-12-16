import numpy as np
import pytest
import torch
from src.study import init, identity, make, fresh
from src.facts import tensor_batch, training_facts, losses, entries, revision
from src.candles import C
from src.evidence import balanced
from src.net import features, prices
from src.review import paired
from src.pool import addresses

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)


def draw(n=8):
    return tensor_batch(torch.Generator().manual_seed(204), n)


def test_alignment_and_inverse():
    a, b = draw()
    net = init(17, "current")
    x = features(torch.cat([a, b]))
    x2 = net.record.inverse(net.record(x))
    torch.testing.assert_close(x2, x, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(
        prices(x),
        torch.cat([a, b]) - torch.cat([a, b])[:, :1, :1],
        atol=3e-5,
        rtol=1e-5,
    )
    h, s, _, rec, p = net(torch.cat([a, b]))
    assert torch.equal(h[:8, 6:], h[8:, 5:-1])
    assert torch.equal(rec[:8, 10:], rec[8:, 9:-1])
    assert h.shape == (16, 512, 4) and s.shape == (16, 8, 32)
    assert torch.equal(h, h.half().float()) and torch.equal(s, s.half().float())
    assert (p[:, :, 1] >= p[:, :, [0, 3]].amax(2)).all()
    assert (p[:, :, 2] <= p[:, :, [0, 3]].amin(2)).all()


def test_constant_and_suffix():
    m = init(405, "current")
    flat = torch.zeros(2, 512, 4)
    assert torch.count_nonzero(m(flat)[4]) == 0
    a, _ = draw()
    newer = a.clone()
    newer[:, -1] += 5.0
    h, s = m(a)[:2]
    hn, sn = m(newer)[:2]
    assert torch.equal(h[:, :-1], hn[:, :-1])
    assert not torch.equal(s, sn)


def test_counts():
    v = np.array(
        [[3, 4, 5, 3, 1, 7, 1, 3, 3, 3, 3, 3, 1, 2, 2, 2, 3, 4]], dtype=np.float32
    )
    assert entries(v, np.array([1]), 3)[0] == 3
    assert entries(v, np.array([2]), 3)[0] == 2
    assert entries(v, np.array([0]), 1)[0] == 1
    a = np.c_[v, [1]]
    b = np.c_[a[:, 1:], [2]]
    assert revision(a, b, 3)[0] == -1
    assert revision(np.c_[v, [2]], np.c_[v[:, 1:], [2], [1]], 3)[0] == 1
    marks, _ = training_facts(torch.from_numpy(a).float()[:, :, None].repeat(1, 1, 4))
    for i, n in enumerate(C["scales"]):
        assert marks[0, :, i].sum().item() == entries(v, np.array([1]), n)[0]
    assert 3 not in C["scales"]
    with pytest.raises(ValueError):
        revision(a, b + 1, 3)


def test_first_bar_and_common():
    x = torch.arange(513, dtype=torch.float32)[None, :, None].expand(1, -1, 4)
    a = features(x[:, :512])
    b = features(x[:, 1:])
    assert a[0, 0, 0] == 0 and b[0, 0, 0] == 0 and torch.equal(a, b)
    assert torch.equal(prices(a), x[:, :512])


def test_mask():
    m = init(4, "current")
    a, _ = draw()
    segments = torch.stack([a[:, 32:96, 3], a[:, 320:384, 3]], 1)
    other = segments.clone()
    other[:, :, torch.arange(64) % 4 >= 2] += torch.randn_like(other[:, :, ::2])
    v = m.cards(segments, 0)
    w = m.cards(other, 0)
    assert torch.equal(v[0], w[0]) and not torch.equal(v[1], w[1])
    assert torch.equal(v.flip(1), m.cards(segments.flip(1), 0).flip(2).flip(1))


def test_equal_initial_and_gradients():
    a, b = draw()
    p, q = [init(919, c) for c in C["arms"]]
    assert identity(p) == identity(q)
    assert torch.equal(p(b)[0], q(b)[0]) and not torch.equal(p(b)[1], q(b)[1])
    for net in [p, q]:
        y, terms, _ = losses(net, a, b, 0)
        assert len(terms) == 7
        for idx, target in [
            (0, net.summary.query),
            (2, net.summary.embedding[0].weight),
            (4, net.record.f[0].weight),
            (5, net.delta_s.weight),
            (6, net.summary.query),
        ]:
            v = torch.autograd.grad(terms[idx], target, retain_graph=True)[0]
            assert v.isfinite().all() and v.norm() > 0
        y.backward()
        assert all(
            p.grad is not None and p.grad.isfinite().all() for p in net.parameters()
        )


def test_probe_and_paired():
    m = init(333, "first")
    a = make(m, m, 100, 64)
    b = make(m, m, 200, 64)
    p, r = fresh(a, b)
    np.testing.assert_allclose(p["state_change"], p["random_change"])
    assert r["support"]["up"] + r["support"]["down"] + r["support"]["same"] == 64
    y = np.array([-1.0, 1.0, 1.0, 0.0])
    assert balanced(y, y) == 1
    assert paired(y, y, -y) == dict(gain=1.0, ci=[1.0, 1.0])


def test_addresses():
    x = np.empty(1026, dtype=[("m", "<i4")])
    x["m"] = np.arange(1026)
    book = [("a", "a1", 1, "development", 0, 1026)]
    out = addresses(book, x, 1, "development")
    assert [q[2] for q in out] == [0, 513]
    assert not addresses(book, x, 5, "development")
