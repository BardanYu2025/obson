import numpy as np
from src.confirm import measure, matching, verify


def test_same_scale():
    a = np.full((10, 576), 10100)
    a[:, 212] += np.array([3, -3, 1, 1, 5, -5, 3, 3, -6, 6])
    c = np.arange(10) // 2
    b = c.copy()
    b[4] = 77
    p, n = matching(a, c, b)
    assert n == 10 and len(p) == 2
    label = verify(a, c, b, p)
    q = np.stack([a, a], -1)[p[:, :2].reshape(-1)]
    for k, v in measure(q, p, 512).items():
        assert (v == label[:, None, :]).all()
    for v in measure(q, p, 48).values():
        assert v.shape == (2, 5, 2)


def test_distinct():
    a = np.full((4, 576), 4000)
    a[0, 221] = 4001
    a[1, 222] = 3999
    a[2, 220] = 4002
    a[3, 220] = 3999
    x = np.zeros(4, dtype="i8")
    p, n = matching(a, x, x)
    assert n == 4 and not len(p)
