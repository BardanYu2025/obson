from src.audit import facts, change, code, grid, pair_auc, split, card
import numpy as np


def test_boundary():
    a = np.array([[1, 5]] * 7)
    b = np.array(
        [
            [5, 6, 5, 7],
            [6, 3, 5, 7],
            [0, -1, 1, -1],
            [0, 2, 1, -2],
            [1, 6, 5, 4],
            [6, 7, 7, 5],
            [0, 2, 1, 1],
        ]
    )
    assert facts(a, b).tolist() == [1, 2, -1, -2, 0, 0, 0]
    assert facts(-a, -b).tolist() == [-1, -2, 1, 2, 0, 0, 0]


def test_reference_change_without_changing_suffix():
    x = np.full((1, 512), 3.0)
    x[0, -100] = 6
    x[0, -32:] = 7
    x[0, -20] = 4
    assert [a[-1] for a in change(x)] == [1, 2]


def test_ordinals():
    x = np.random.default_rng(15).integers(0, 256, size=(4, 512))
    assert code(x).nbytes == 4 * 512
    for n in (32, 64, 128, 256):
        np.testing.assert_array_equal(facts(*split(x, n)), facts(*split(code(x), n)))
    y = np.arange(-2, 3)
    assert card(y, y)["macro"] == 1 and card(y, -y)["out_macro"] == 0
    assert pair_auc(np.array([1, 2]), np.array([1, 3])) == 0.625


def test_grid():
    x = 110 + np.random.default_rng(441).integers(0, 9, (4, 512)).astype(float)
    out = grid(x, x, x, np.ones((4, 1)))
    for item in out.values():
        for v in item.values():
            assert v["turn_guard"] and v["net_recall"] == 1 and v["price"] == 0
