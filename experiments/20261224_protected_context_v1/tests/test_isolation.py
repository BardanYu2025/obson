import itertools
import numpy as np
import torch
from src.readout import calibrate, quote as old
from src.store import (
    quote,
    pack,
    codes,
    record,
    requests,
    local_features,
    Model,
    target,
)
from src.data import fraction, material
from src.checks import location, chunk, whole, wall
from src.study import digest
from src.market import adjacent, data
from src.identity import CFG


def mock(n=128):
    torch.manual_seed(11)
    z = torch.randn(24, 4096)
    z[:, 0] = n
    z[:, 1:3] = 1
    z[:, 8 * n :] = 0
    x = torch.randn(24, n, 4)
    x[:, 0, 0] = 0
    return z, calibrate(z, x), x


def test_gradients():
    z, w, x = mock()
    c = torch.randn(24, 127, 4, requires_grad=True)
    a = pack(z, c, w)
    assert torch.autograd.grad(quote(a, w).sum(), c)[0].count_nonzero() == 0
    torch.testing.assert_close(quote(a, w), old(z, w), rtol=1e-5, atol=2e-6)
    assert torch.equal(codes(record(a)), c)
    assert a[:, 1024:].count_nonzero() == 0


def test_all_holdouts():
    z, w, x = mock()
    alt = x.clone()
    alt[:, 2:64:3] += torch.randn_like(alt[:, 2:64:3]) * 50
    other = z + 1e5
    other[:, 0] = 128
    m = Model("learn")

    def make(z, x):
        return record(pack(z, m.writer(local_features(x)), w))

    a, b = make(z, x), make(other, alt)
    assert not torch.equal(a, b)
    assert torch.equal(m.ask(codes(a)), m.ask(codes(b)))
    assert not torch.equal(target(x), target(alt))


def test_exact_addresses():
    c = torch.arange(127.0).reshape(1, -1, 1).expand(-1, -1, 4)
    a, g = requests(c)
    assert a[0, :, 0].tolist() == list(range(0, 63, 3))
    assert g[0, 0] == 95
    x = torch.arange(512).reshape(1, 512, 1)
    pieces = whole(x)
    t = torch.arange(1, 512).reshape(1, 511, 1)
    assert torch.equal(chunk(t), pieces[:, 1:, :])


def test_wall_recomputed():
    z, w, _ = mock()

    class Blank:
        def encode(self, x):
            q = z[: len(x)].clone()
            q[:, 2] = x[:, -1, 3].abs() + 1.0
            return q

    assert wall(Blank(), {"m": Model("learn").eval()}, w)["all_views_equal"]


def test_market_does_not_use_the_answers():
    v = np.random.default_rng(0).normal(size=(3, 512))
    feats, lab, d = data(v)
    assert d == [12, 32, 40, 48] and lab.shape == (3, 84)
    u = v.reshape(3, 4, 128).copy()
    u[:, :, 2:64:3] *= -9
    z, y, _ = data(u)
    assert np.array_equal(z, feats)
    assert not np.array_equal(lab, y)
    assert np.allclose(z[:, :, 0], 1.0)
    assert np.array_equal(z[:, :, 1], v.reshape(3, 4, 128)[:, :, 0:63:3].reshape(3, 84))


def test_permutation():
    pool = np.array(list(itertools.permutations([1.0, -1.0, 0.0, 2.0])))
    np.testing.assert_allclose(adjacent(pool).mean(), 0.0, atol=1e-12)


def test_match_and_detach():
    z, w, x = mock()
    keys = set()
    for k in CFG["methods"]:
        torch.manual_seed(7)
        m = Model(k)
        keys.add(digest(m))
        m.loss(z, x, w).backward()
        assert all((p.grad is None) == (k == "fixed") for p in m.writer.parameters())
        assert m.reader[0].weight.grad.norm() > 0
        assert (m.reader[0].weight.grad[:, 4:].norm() == 0).item() == (k == "local")
    assert len(keys) == 1


def test_location_and_signs():
    s = torch.ones(2, 511)
    s[0, 97:] = -1
    s[1, :316] = -1
    err, ok, est = location(s, torch.tensor([1.0, -1.0]), torch.tensor([98, 317]))
    assert err.sum() == 0 and ok.sum() == 2 and est.tolist() == [98, 317]


def test_length_and_scale():
    x, t, _ = material(7, 5, 128, "unit")
    y, r, _ = material(7, 5, 512, "vary")
    assert torch.equal(t, r)
    assert torch.equal(fraction(x).sign(), fraction(y[:, :128]).sign())
    assert torch.equal(fraction(x), fraction(x * 4 + 8))
    assert not fraction(x * 0).any()
