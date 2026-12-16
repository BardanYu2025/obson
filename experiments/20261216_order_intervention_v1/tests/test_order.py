import numpy as np
import pytest
from src.study import support, swap


def test_only_one_field():
    x = np.array([[[4, 6, 2, 4], [4, 8, 3, 4]], [[4, 4, 2, 3], [7, 9, 6, 8]]])
    for field in [1, 2]:
        alt, ok = swap(x, field)
        assert ok.tolist() == [True, False]
        assert np.array_equal(swap(alt, field)[0], x)
        assert np.all(alt[:, :, [0, 3]] == x[:, :, [0, 3]])
    with pytest.raises(ValueError):
        swap(x, 3)


def test_flat_and_equal():
    x = np.array([[[4, 5, 4, 4], [4, 4, 3, 4]], [[4, 5, 4, 4], [4, 5, 3, 4]]])
    assert not swap(x, 1)[1].any()


def test_address():
    x = np.zeros(1023, dtype=[("x", "<f8", 7)])
    x["x"][254:256, :4] = [[4, 6, 2, 4], [4, 8, 3, 4]]
    result = support(x, [("aa", 0, 0, 0)], 2)
    assert result["count"] == 1 and result["first_larger"] == 0
