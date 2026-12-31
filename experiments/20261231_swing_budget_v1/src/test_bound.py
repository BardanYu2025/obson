import numpy as np
from itertools import product
from market import grid


def exact(v, t):
    L = [0]
    for j in range(1, len(v) + 1):
        L.append(min(1 + L[i] for i in range(j) if np.ptp(v[i:j], axis=0).max() <= t))
    return L[-1]


def test_global_optimum():
    x = np.array(list(product([0, 1, 3], repeat=6)))
    z = np.stack((x, np.roll(x, 2, axis=1)), axis=-1)
    t = np.array([0, 1, 2, 3])
    np.testing.assert_equal(grid(z, t), [[exact(row, d) for d in t] for row in z])


def test_random_four():
    x = np.random.default_rng(225).normal(size=(40, 18, 4))
    t = np.array([1.0, 2.0, 4.0])
    np.testing.assert_equal(grid(x, t), [[exact(row, d) for d in t] for row in x])
