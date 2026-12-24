import numpy as np
import torch
import pytest
from src.tree import cover, layout, prices, write, Reader, combine, compress, matrices
from src.data import walk, stream
from src.readout import calibrate, decode
from src.study import objective
from src.score import rival, touch, peak, eligible, query
from src.market import ticks, locations, judged


def toy(n):
    g = np.random.default_rng(27)
    w = (np.eye(4), np.zeros(4), np.eye(6, 3))
    z = g.normal(size=(4, 4 * n + 4)).astype("f4")
    z[:, :3] = [n, 100, 1]
    return z, w, g.normal(size=(4, 2))


@pytest.mark.parametrize("n", [1, 2, 17, 125, 512])
def test_coverage_and_summary(n):
    p, w, key = toy(n)
    x = prices(p, w)
    z = write(p, w, key)
    assert np.array_equal(prices(z, w), x)
    a = n // 5
    b = max(a + 1, n - n // 7)
    ix = cover(n, a, b)
    assert [j for i in ix for j in range(*layout(n)[i][:2])] == list(range(a, b))
    assert len(ix) <= max(1, 2 * int(np.ceil(np.log2(n))))
    if n > 1:
        s = x @ key
        mm = s.max(1)
        lz = np.log(np.exp(s - mm[:, None]).sum(1)) + mm
        y = (np.exp(s - lz[:, None]) * x[:, :, [1, 2]] * [1, -1]).sum(1)
        np.testing.assert_allclose(
            z[:, 4 * n + 4 : 4 * n + 8], np.column_stack([y, lz]), atol=1e-6
        )
        z[:, 4 * n + 4 :] = np.nan
        assert np.array_equal(prices(z, w), x)
    hard = write(p, w, key, True)
    for i in range(len(p)):
        r = Reader(hard[i], w, key, "hard")
        j = r.locate(a, b)
        expected = x[i, a:b, [1, 2]] * np.array([[1], [-1]])
        assert np.all(expected[np.arange(2), j] == expected.max(1))
        np.testing.assert_array_equal(
            r.touch(a, b, [0.25, 0.5]),
            touch(x[i : i + 1, a:b], np.array([[0.25, 0.5]]))[0],
        )
        assert r.used <= 4096


def test_combine_flat():
    v = np.array([[1.0, -2.0, 10.0, -10.0]])
    u = v + 1
    t = v * 1.2
    np.testing.assert_allclose(
        combine(combine(v, u, False), t, False), combine(v, combine(u, t, False), False)
    )
    # The heavier half need not contain the largest singleton.
    v = np.array([[2.0, 1.0, 2.0, 1.0]])
    u = np.array([[1.8, 0.0, 1.8, 0.0]])
    g = combine(u, u, False)
    assert g[0, 2] > v[0, 2] and g[0, 0] < v[0, 0]


def test_frozen_projection():
    g = stream(273)
    x = walk(g, 64, 16)
    z = torch.zeros(64, 4096)
    z[:, :3] = torch.tensor([16, 100, 1])
    z[:, 3 : 8 * 16] = torch.randn(64, 8 * 16 - 3, generator=g)
    w = calibrate(z, x)
    t = compress(z, w)
    np.testing.assert_allclose(
        prices(t, matrices(w)), decode(z, w).numpy(), atol=3.0e-6
    )


def test_price_only_gradient():
    x = walk(stream(923), 8, 16).double()
    key = torch.zeros(4, 2, dtype=torch.double, requires_grad=True)
    assert torch.autograd.gradcheck(lambda a: objective(x, x, a), key)
    objective(x, x, key).backward()
    assert (key.grad.abs().sum(0) > 0).all()


def test_rival_identity():
    x, t, a = rival()
    part = x.numpy()[np.arange(len(x))[:, None], a[:, None] + np.arange(128)]
    h, low = peak(part).T
    assert eligible(part).all() and np.array_equal(low[:192], h[192:])
    assert (h[:96] < low[:96]).all() and (h[96:192] > low[96:192]).all()
    assert torch.allclose((x[:96] - x[96:192]).abs().sum((1, 2)), t[:96, 0] * 2)


def test_first_query():
    x = np.full((1, 512, 4), 100)
    x[0, 11, 1] = 102
    x[0, 33, 2] = 98
    z = ticks(x)
    pos = locations(z, np.array([[0]]), 64)
    assert pos.tolist() == [[11, 33]] and z.nbytes == 128
    assert judged(x[:, :64], pos, 64).tolist() == [[1, 1, 1, 1]]
    pos = locations(z, np.array([[12]]), 20)
    assert pos.tolist() == [[-1, -1]]
    assert not judged(x[:, 12:32], pos, 20).any()


def test_query_unaligned():
    p, w, k = toy(128)
    v = prices(p, w)
    z = {
        a: write(p, w, np.zeros_like(k) if a == "init" else k, hard=a == "hard")
        for a in ("mean", "init", "hard")
    }
    q = query(v, np.ones((4, 1)), v, z, w, k, np.array([3, 12, 20, 44]), 64)
    assert q["methods"]["hard"]["first_both"] == 4
    assert q["methods"]["hard"]["exact"] == 4


def test_first_read_paired():
    from src.market import compare, stamp

    raw = np.full((2, 512, 4), 100)
    raw[0, 5, 1] = raw[1, 21, 1] = 105
    raw[0, 21, 2] = raw[1, 5, 2] = 95
    pos = np.zeros((2, 1), dtype=int)
    old = dict(
        position_digest=stamp(pos),
        pair_digest=stamp(np.array([[0, 1]])),
        pairs=1,
        paired_joint=dict(by_block=[[0, 1, 0.5, 0.0, 1.0]]),
    )
    q = compare(raw, pos, np.zeros(2, int), np.zeros(2, int), ticks(raw), 64, old)
    assert q["paired"] == [1.0] * 4
    assert q["diff"]["fixed"]["mean"] == 0.5


def test_normalizer_never_used_for_first_touch():
    p, w, key = toy(512)
    z = write(p, w, key)
    old = Reader(z[0], w, key, "mean")
    h = old.touch(37, 405, [1.4, 1.5])
    usage = old.used
    z[:, 2052:].reshape(4, 511, 4)[:, :, 2:] = np.nan
    new = Reader(z[0], w, key, "mean")
    assert new.touch(37, 405, [1.4, 1.5]) == h and new.used == usage
    assert usage <= 4 * 368 + 3
