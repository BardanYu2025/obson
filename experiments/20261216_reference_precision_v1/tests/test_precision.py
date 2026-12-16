import torch
import numpy as np
from src.check import observe, panel, compare
from src.utils import init, entries, tensor_batch, revision

torch.set_num_threads(1)


def test_equal():
    a = np.array([[3, 2, 2, 2, 3, 4, 5, 2, 3]])
    assert entries(a, np.array([2]), 3)[0] == 1
    assert entries(a, np.array([1]), 3)[0] == 1
    x = np.c_[a, [2]]
    y = np.c_[a[:, 1:], [2], [2]]
    assert revision(x, y, 3)[0] == 0


@torch.inference_mode()
def test_frozen():
    for arm in ["first", "current"]:
        m = init(5, arm)
        x, _ = tensor_batch(torch.Generator().manual_seed(16), 6)
        x = x.round()
        direct, replay, p = observe(m, x)
        assert torch.equal(replay, m(x)[1].flatten(1))
        assert torch.equal(p, m(x)[4][:, :, 3])
        shifted = x + 8
        assert torch.equal(direct, observe(m, shifted)[0])
        flat = observe(m, torch.zeros_like(x))
        assert torch.equal(flat[0], flat[1])


@torch.inference_mode()
def test_small():
    m = init(8, "current")
    a = panel(14, 64, 1.0, m, m)
    b = panel(15, 64, 1.0, m, m)
    s, d = compare(a, b)
    assert np.allclose(d["random"], d["direct"])
    assert sum(s["support"].values()) == 64
