import numpy as np
import torch
from src.core import Memory, crop, visible
from src.market import retrieval
from src.run import batch, mask_batch


def test_masks_shared_and_disjoint():
    rng = np.random.default_rng(6)
    m = mask_batch(rng, 6)
    x = crop(batch(rng)[0][:, 1:])
    assert (m.reshape(6, 256, 2).sum(-1) == 1).all()
    assert torch.equal(m, m[:1].repeat(6, 1))
    t = visible(x, m)
    a = x.clone()
    a[~m] = 100
    assert torch.equal(t, visible(a, m))
    assert not (visible(x, m) * visible(x, ~m)).any()


def test_interventions_only_change_comparisons():
    rng = np.random.default_rng(1)
    a = batch(rng)
    model = Memory(10)
    left = mask_batch(rng, 6)
    val = {
        k: model.objective(*a, True, True, (k, left))
        for k in ("prior", "disjoint", "within", "between", "aligned", "stop")
    }
    base = model.objective(*a, True, True)
    assert torch.equal(base, val["prior"])
    assert torch.equal(val["stop"], val["disjoint"])
    for v in val.values():
        assert torch.equal(v[[0, 1, 2, 4, 5, 7]], base[[0, 1, 2, 4, 5, 7]])
    assert val["within"][3] == val["disjoint"][3] and val["within"][6] == base[6]
    assert val["between"][6] == val["disjoint"][6] and val["between"][3] == base[3]
    assert val["disjoint"][6] != base[6] and val["disjoint"][3] != base[3]


def test_counts():
    z = np.ones((3, 16))
    assert (retrieval(z, z) == 0.125).all()
    z[:, 2] = 4
    assert (retrieval(z, z) == 1).all()
    assert (retrieval(z, np.roll(z, 4, axis=1)) == 0).all()
