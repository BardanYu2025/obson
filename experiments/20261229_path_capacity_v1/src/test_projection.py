import numpy as np
from audit import project, coord, margin


def test_projection():
    x = np.random.default_rng(45).normal(size=(20, 3, 2, 64, 4))
    for i in [0, 1]:
        v = coord(x, i)
        p = project(v, 32)
        assert np.allclose(p[..., ::-1], p * (-1 if i else 1))
        assert np.allclose(p.sum(-1), 0)
        assert np.all(np.linalg.norm(p, axis=-1) <= 1 + 1.0e-10)
        f = (p[..., 0, :, None] * p[..., 1, None, :]).reshape(20, 3, -1)
        assert np.allclose(margin(p), (f[:, 0] * (f[:, 1] - f[:, 2])).sum(1))
        assert np.allclose(project(v, 64), v)
