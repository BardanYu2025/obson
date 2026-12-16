import numpy as np
from src.study import audit, candle, codec, loss, match, restore, visible


def test_quotes():
    for amp in (1, 2000, 4000000, 10**11):
        x = np.arange(512 * 4).reshape(512, 4)[:, [1, 3, 0, 2]] + 50000
        x[51, 1] += amp
        assert np.array_equal(restore(codec(x)), x)
    z = np.ones((512, 4), int)
    assert np.array_equal(restore(codec(z)), z)


def test_leak():
    x = np.tile(np.array([5, 7, 4, 6]), (2, 512, 1))
    before = visible(x)
    x[:, 224:288] = [7, 8, 1, 2]
    assert all(np.array_equal(a, b) for a, b in zip(before, visible(x)))
    assert np.all(before[-1].sum((1, 2)) == 382)
    assert np.all(candle(x[:, :1]) == 17)
    assert np.all(candle(x[:, 240:241]) == 5)
    assert loss(np.array([[0.5, 0.5]]), np.array([[1, 0]])).item() == 1


def test_control():
    x = np.zeros(4 * 1023, dtype=[("x", "<f8", 7)])
    x["x"][:, :4] = [5, 7, 4, 6]
    a = [("aa", j // 2, j * 1023, 0) for j in range(4)]
    assert match(a, np.ones(4))[0].tolist() == [0, 2]
    d = audit(x, {"*": np.ones(18) / 18}, a, 512)
    assert d["gain_swapped"][0] == 0 and not d["context"]
