import numpy as np
import torch
from src.market import budget
from src.questions import cross, first_hit, interactions
from src.transport import Map, limit


def test_budget():
    for n in (512, 513, 575, 576, 577, 1024, 1088, 2048, 67777):
        for i, row in enumerate(budget([n])):
            ends = sorted({512, n, *range(512 + 64 * i, n + 1, 512)})
            assert len(ends) == row["full"] and max(np.diff([0] + ends)) <= 512
    assert budget([3, 7])[0]["padded"] == 12


def test_mixed_difference():
    a, b, c, d = np.indices((4,) * 4)

    def rel(x):
        return np.maximum(0, x)

    assert np.array_equal(
        cross(a, b, c, d), rel(a - d) + rel(b - c) - rel(a - c) - rel(b - d)
    )
    assert np.array_equal(-cross(a, b, c, d), cross(b, a, c, d))
    x = np.arange(512 * 4).reshape(1, 512, 4) + 1
    assert np.allclose(interactions(x, 16), interactions(x * 2, 16))
    x = np.ones((2, 512, 4))
    x[1, [2, 3], 1] = 4
    x[1, 7, 2] = 0.5
    x[1, 305, 1] = 7
    assert first_hit(x)[0].tolist() == [-1, 3]
    assert not first_hit(x)[1].any()


def test_inverse():
    torch.manual_seed(159)
    t = Map(7, 4).double()
    for p in t.parameters():
        assert torch.linalg.matrix_norm(limit(p), 2) <= 1 + 1e-12
    x = torch.randn(8, 14, dtype=torch.float64)
    torch.testing.assert_close(t.inverse(t(x)), x, atol=1e-12, rtol=0)
    assert (t(x).norm(dim=1) <= 2.619 * x.norm(dim=1)).all()


def test_complete_artificial_pipeline():
    from src.checks import inspect_shapes

    row = inspect_shapes()
    assert row["parameters"]["position"] == 512 * 4094
    assert row["lengths"][-1]["n"] == 512
    assert all(z["price_gradient_identical"] for z in row["lengths"])
