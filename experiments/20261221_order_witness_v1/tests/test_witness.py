import numpy as np
from src.witness import draw, vectors, answer, intervals
from src.clock import compare
from src.codec import Model
import torch


def test_symmetry():
    d = draw(32, 187, False)
    raw = vectors(None, d)
    assert raw.shape == (32, 2, 4)
    assert np.array_equal(raw[:, 0], raw[:, 1])
    assert (answer(raw, d[2], raw, d[2]) == 0.5).all()
    # A synthetic perfect ordering witness to make sure sign decisions are correct.
    t = np.eye(4)[np.arange(32) % 4, :2] * 2 - 1
    v = np.pad(np.stack([t, -t], 1), ((0, 0), (0, 0), (0, 2)))
    assert (answer(v, t, v, t) == 1).all()


def test_no_updates():
    model = Model()
    with torch.no_grad():
        model.g.write.weight.normal_()
    model.eval().requires_grad_(False)
    d = draw(47, 157, True)
    a = vectors(model, d)
    assert (a[:, 0] != a[:, 1]).any() and not any(
        p.grad is not None for p in model.parameters()
    )


def test_bounds():
    t = np.ones((20, 8))
    t[:4, 7] = -1
    t[5, 2] = np.nan
    results = compare(t, np.arange(20) != 5, np.arange(20) // 2)
    assert np.isclose(results["adverse"]["estimate"][2], 0.15)
    assert intervals(np.ones((10, 2))) == [[1, 1, 1], [1, 1, 1]]
