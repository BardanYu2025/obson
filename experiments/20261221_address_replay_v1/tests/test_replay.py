import torch
import numpy as np
from src.review import write, view, replay, endpoint, report
from src.focus import Joint
from src.artificial import encode, candles, snippets, twins


@torch.no_grad()
def test_restore():
    g = torch.Generator().manual_seed(501)
    model = Joint()
    x = encode(candles(18, g))
    r = write(model, x)
    x2, z, a = view(model, r)
    assert torch.equal(x2, x)
    assert torch.equal(z, model.base.read(model.base(x, True)))
    assert (a[:, :2] >= 479).all() and (a < 511).all()
    assert torch.equal(r[:, 336:], x[:, 336:])


@torch.no_grad()
def test_control():
    g = torch.Generator().manual_seed(17)
    model = Joint()
    for side in [0, 1]:
        x, y, at = snippets(14, g, side)
        f = replay(model, x, side, model.base)
        v = f["correct"][:, 8:12]
        assert (
            (v[:, :2].sum(1) < v[:, 2:].sum(1)) == ((y == 1) if not side else (y == 0))
        ).all()
        assert report(y, y)["both"] == 1
        for length in [32, 511]:
            x, y, a = twins(16, g, length, side)
            f = replay(model, x, "wick")
            j = 32 + (0 if length == 32 else 6) + 3 * side
            score = (f["correct"][:, j : j + 2] >= 0).sum(-1)
            assert np.array_equal(score, y)
