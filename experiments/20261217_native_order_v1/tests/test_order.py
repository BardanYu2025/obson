import numpy as np
import pytest
from src.run import assemble, facts, votes


def test_match():
    n = 1008
    rows = [(str((j // 2) % 3), j // 84, j) for j in range(n)]
    order = np.arange(n) % 2
    phase = (np.arange(n) // 6) % 2
    zeros = order * 0
    x, original = assemble(
        rows, phase, order >= 0, order, zeros, zeros, np.random.default_rng(77)
    )
    assert original >= len(x) > 100 and np.unique(x).size == x.size
    assert all(
        rows[i][0] != rows[j][0]
        and rows[j][:2] == rows[k][:2]
        and rows[i][1] < rows[j][1]
        and order[j] != order[k]
        for i, j, k in x
    )


def test_order():
    y = np.sin(np.linspace(0.2, 6.2, 16))
    a = np.stack([y, y, -y, np.zeros_like(y)]) + 100
    p = np.repeat(a[..., None], 4, axis=2)
    valid, order, unique, _, _ = facts(p)
    assert valid.tolist() == unique.tolist() == [True, True, True, False]
    assert order[:3].tolist() == [1, 1, 0]
    for k, v in votes(p, np.array([[0, 1, 2], [0, 2, 1]]), order).items():
        np.testing.assert_array_equal(v, np.ones(2))
    p[0, 0, 1] = p[0, :, 1].max()
    assert not facts(p)[2][0] and facts(p)[1][0] == 1
    p[0, 0, 0] = 0
    with pytest.raises(ValueError):
        facts(p)
