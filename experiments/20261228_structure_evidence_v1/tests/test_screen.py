import importlib.util
from pathlib import Path
import numpy as np

spec = importlib.util.spec_from_file_location(
    "screen", Path(__file__).resolve().parents[1] / "src/screen.py"
)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_order():
    high = np.array([[9, 8], [9, 9], [9, 7], [7, 9]])
    low = np.array([[4, 1], [2, 1], [2, 3], [2, 3]])
    assert m.order(high, low).tolist() == [-1, 0, 0, 1]


def test_balanced_and_ties():
    q = np.repeat((100 + np.arange(512))[None, :, None], 4, axis=0)
    q = np.repeat(q, 4, 2)
    q[2:] = q[2:, ::-1].copy()
    q[1::2, :, 1] = 1000
    q[1::2, 0, 1] = 2000
    q[1::2, :, 2] = 20
    q[1::2, -1, 2] = 1
    q[3, :, 1:3] = q[3, ::-1, 1:3].copy()
    a = m.stats(np.arange(4), np.arange(4), m.compute(q))
    assert a["cells"] == [1] * 4 and a["order"]["drift"]["balanced"] == 0.5
    assert a["order"]["coarse"]["balanced"] == 0.5


def test_context():
    c = np.array([[7] * 448 + [2] * 48 + [5] * 16, [8] * 512])
    assert m.context(c, 64).tolist() == [1, 0]
    assert m.context(c, 512).tolist() == [-1, 0]
    rng = np.random.default_rng(16)
    x = rng.integers(10, 30, (7, 512))
    for width in (64, 128, 512):
        ref = [
            np.sign(
                sum(int(a > b) - int(a < b) for a in r[-16:] for b in r[-width:-16])
            )
            for r in x
        ]
        reverse = x.copy()
        reverse[:, -width:-16] = reverse[:, -width:-16][:, ::-1]
        assert m.context(x, width).tolist() == m.context(reverse, width).tolist() == ref
