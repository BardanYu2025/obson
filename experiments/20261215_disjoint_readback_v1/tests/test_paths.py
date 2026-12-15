import numpy as np
import pytest
import torch
from src.synthetic import Prototype, views, sample
from src.market import choose, scores


def test_path():
    g = torch.Generator().manual_seed(15)
    x, ids = sample(g, 8, True)
    n = Prototype()
    assert (ids[:, 0, -1] < ids[:, 1, 0]).all()
    v, b = views(x, ids)
    k = n.cards(b, False)
    torch.testing.assert_close(k[:, 0], k[:, 1], atol=1e-5, rtol=0)
    z = n.encode(v)
    assert z.dtype == torch.float16 and z.shape == (8, 256)
    q = n.read(z, ids)
    torch.testing.assert_close(q.flip(1), n.read(z, ids.flip(1)))
    with pytest.raises(AssertionError):
        n.read(z.float(), ids)
    _, _, margin, _ = n(x, ids, True, 0)
    assert torch.isfinite(margin).all()


def test_blindness():
    x, ids = sample(torch.Generator().manual_seed(18), 6, False)
    for offset in range(8):
        old, key = views(x, ids, offset)
        a = old[:, :, 4:]
        y = views(x + 100 * (1 - a), ids, offset)[0]
        assert torch.equal(y, old)
        assert torch.equal(views(x + 10 * a, ids, offset)[1], key)


def test_market():
    x = np.ones((512, 4)) * 100.0
    assert choose(x, 9) is None
    t = np.stack([x[:32], x[:32]])[None]
    assert (scores(t) == 0.5).all()
    x[:, 1] = 101
    x[::3, 3] = 100.5
    a, b, n = choose(x, 9)
    assert abs(a - b) >= n + 8 and not np.array_equal(x[a : a + n], x[b : b + n])
