import numpy as np
from diagnose import algebra, design, intervention, features, check, cell, SPANS


def make(n, side=1):
    q = np.tile([99, 100, 98, 99], (5, 512, 1))
    k = 512 - n // 2
    for i, (a0, a1, b0, b1) in enumerate(
        [
            (102, 108, 101, 105),
            (103, 106, 107, 111),
            (102, 108, 103, 105),
            (102, 108, 101, 102),
            (102, 103, 104, 104),
        ]
    ):
        q[i, [k - 8, k - 9, 504, 503], 1] = a0, a1, b0, b1
    if side < 0:
        q = 210 - q[:, :, [0, 2, 1, 3]]
    return q * 10000


def test_design():
    for n in SPANS:
        for side in (1, -1):
            q = make(n, side)
            ok, loc, m = design(q, n, side)
            assert ok.tolist() == [True] * 4 + [False]
            assert [
                np.flatnonzero(m[k]).tolist()
                for k in ["switch", "separated", "nested", "tie"]
            ] == [[0], [1], [2], [3]]
            for a, b in [(0, 0), (0, 1), (1, 0), (1, 1)]:
                y = intervention(q[ok], loc, side, a, b, True)
                np.testing.assert_array_equal(
                    np.sort(y, axis=1), np.sort(q[ok], axis=1)
                )
                assert np.array_equal(features(y)[0], features(q[ok])[0])
                assert (y != q[ok]).sum() == 2 * (a + b) * ok.sum()
            same, paired = check(q[ok], loc, side, True)
            assert same.all() and (paired == 0).all()
            _, naive = check(q[ok], loc, side, False)
            assert (naive > 0).all()


def test_invalid_donor_and_time():
    q = make(96)[:1]
    q[:, 503, [0, 3]] = 1030000
    assert not design(q, 96, 1)[0].any()
    q = make(96)[:1]
    q[:, 2, 1] = 1240000
    assert design(q, 96, 1)[1][0, 1] == 455


def test_counterexamples():
    s = algebra()
    assert s["same_encoder_different_extensions"][-1] == dict(
        gain=4, inject=12, erase=-12
    )
    assert s["bijective_difference"] == [0, -3]
    assert s["product"] == [24, 24]


def test_support():
    q = make(96)
    tape = np.column_stack((np.arange(5 * 512), q.reshape(-1, 4)))
    data = dict(
        index=np.arange(5) * 512,
        calendar=(np.array(["x"] * 5), np.arange(5), np.arange(5)),
    )
    r = cell(tape, data, 96, 1)
    assert r["possible"] == 4 and r["switch"]["n"] == 1 and not r["passed"]
    tape[:, 2] = 1000000
    assert not cell(tape, data, 96, 1)["passed"]
