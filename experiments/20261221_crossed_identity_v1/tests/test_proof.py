import numpy as np
from src.proof import build, scored, C
from src.census import valid, available


def test_matrix():
    high = np.array([1, 2])[None, :, None]
    now = np.array([1.5, 3])[None, :, None]
    close = np.array([0.5, 1.5])[None, :, None]
    assert valid(high, now, close).all()
    assert valid(high, now[:, ::-1], close[:, ::-1]).all()
    assert not valid(high, now, close * 0).any()
    assert not valid(high, now * 2, close).any()
    assert not available(np.zeros((4, 512, 4))).any()


def test_null():
    for w in (True, False):
        v = build(C["cal"] + 8, 27, [2, 16], w)
        result = scored(None, v, False)
        assert (result[:, 2] == 0.5).all() and (result[:, 1] == 0).all()
        assert (result[:, 0] <= 0.75).all()
