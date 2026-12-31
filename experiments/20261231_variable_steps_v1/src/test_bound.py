import itertools
import numpy as np
from market import UNIT, pack, unpack, rank, unrank, count, bits, audit, choose


def test_count_and_complete():
    for n in range(1, 5):
        for k in range(5):
            seq = list(
                r
                for r in itertools.product(range(-k, k + 1), repeat=n)
                if sum(map(abs, r)) <= k
            )
            assert len(seq) == count(n, k)
            assert sorted(rank(r, k) for r in seq) == list(range(len(seq)))
            for r in seq:
                assert tuple(unrank(rank(r, k), n, k)) == r
    assert bits(32) == 61 and bits(512) == 952


def test_wire():
    g = np.random.default_rng(4600)
    for n in (32, 512):
        big = np.zeros(n, dtype=np.int64)
        big[:] = n * UNIT
        for x in (
            big,
            -big,
            big * 0,
            np.arange(n) * UNIT,
            -np.arange(n) * UNIT,
            g.integers(-UNIT, UNIT, n).cumsum(),
        ):
            b = pack(x)
            assert len(b) * 8 == n * 2
            y = unpack(b)
            assert max(abs(x - y)) <= UNIT
            i, j = np.triu_indices(n, 1)
            show = np.sign(y[i] - y[j])
            truth = np.sign(x[i] - x[j])
            assert ((show == 0) | (truth == show)).all()
            assert (show[abs(x[i] - x[j]) >= 2 * UNIT] != 0).all()


def test_equal_boundaries():
    x = np.resize(np.array([0, 2 * UNIT, 0, -2 * UNIT]), (1, 32))
    q, h = choose(x // 2)
    assert h[0] == 0 and np.max(abs(q)) <= 1
    assert audit(np.ones((1, 32, 4)))["coverage"].item() == 0


def test_outside_bound():
    import pytest
    big = np.zeros(32,dtype=np.int64)
    big[0]=32*UNIT
    with pytest.raises(ValueError,match='variation budget'):
        pack(big)
