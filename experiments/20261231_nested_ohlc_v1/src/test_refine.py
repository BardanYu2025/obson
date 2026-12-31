from itertools import product
import torch
from refine import aggregate, split, legal, merge, details, intervals, edges
from screen import chain, witness


def test_partition():
    for n in (1, 3, 8, 9, 13, 35, 128, 255, 511, 512):
        x = torch.arange(4 * n).reshape(n, 4).double()
        for w in (8, 16, 32, 64, 128, 256, 512):
            a = aggregate(x, w)
            for row, (i, j) in zip(a, intervals(n, w), strict=True):
                assert row.tolist() == [
                    x[i, 0],
                    x[i:j, 1].max(),
                    x[i:j, 2].min(),
                    x[j - 1, 3],
                ]
            assert len(list(edges(n, w))) == min(w, n)


def test_invalid_predictions_still_fit_flat_and_gapped_parents():
    for p, d in product(
        ([1.0, 1.0, 1.0, 1.0], [0.0, 5.0, -4.0, 1.0]),
        ([13.0, -99.0, 12.0, -11.0], [0.0, 1.0, 0.0, 0.0]),
    ):
        parent = torch.tensor(p)
        a, b = split(parent, torch.tensor(d))
        assert legal(a) and legal(b)
        assert torch.equal(merge(a, b), parent)


def test_one_tick_wick_and_gap():
    x = torch.tensor([[7, 7, 7, 7], [8, 8, 8, 8], [8, 9, 8, 8], [8, 8, 8, 8]]).double()
    for a, b in zip(x[:-1], x[1:]):
        u, v = split(merge(a, b), details(a, b))
        assert torch.equal(a, u) and torch.equal(b, v)
    for n in (1, 5, 8, 9, 21, 256, 511, 512):
        assert chain(n, x.repeat(128, 1)[:n])[0] == 0


def test_finite_bound():
    y = torch.randn(
        600, 4, generator=torch.Generator().manual_seed(100), dtype=torch.float64
    )
    y[:, 1] = y.max(-1).values + 1
    y[:, 2] = y.min(-1).values - 1
    d = y.roll(9, 0)
    q = y.roll(21, 0)
    r = d.roll(7, 0)
    a, b = split(y, d)
    u, v = split(q, r)
    err = torch.maximum((a - u).abs(), (b - v).abs()).amax(-1)
    base = (y - q).abs().amax(-1)
    assert (err + 1e-12 >= base).all()
    assert (err <= base + (d - r).abs().amax(-1) + 1e-12).all()


def test_correction_signal():
    assert witness()["leaf_gradient"] == 0
    assert witness()["raw_gradient"] == 1
