import numpy as np
from audit import split, blocked, READS
from contrast import twins, features, panel
from collections import Counter


def test_same_baseline():
    z = np.arange(42)[None, :]
    d = split(dict(recent=z, address=np.array([[500, 505]])))
    v = np.concatenate(
        [d[k].reshape(1, 3, -1) for k in ("anchor", "scale", "clock", "prev", "last")],
        axis=2,
    )
    assert np.array_equal(v.flatten(), z.flatten())
    assert d["slot"].sum() == 0 and abs(d["slot"]).sum() == 2
    assert all(
        "slot" not in READS[k] for k in ("last", "shape", "prev", "recent", "unseen")
    )


def test_scale():
    r = np.random.default_rng(13)
    q = np.tile([100.0, 110.0, 90.0, 100.0], (10, 18, 1))
    q[:, :, 3] += r.integers(-5, 5, (10, 18))
    t = np.tile(np.arange(18) * 5, (10, 1))
    a = features(q, t)
    b = features(4 * q, t + 11)
    for key in ["sign", "body", "pool"]:
        np.testing.assert_allclose(a[key], b[key])
    np.testing.assert_allclose(
        a["recent"].reshape(-1, 3, 14)[:, :, 6:],
        b["recent"].reshape(-1, 3, 14)[:, :, 6:],
    )


def test_matching():
    q = np.tile([100, 106, 99, 100], (6, 18, 1))
    t = np.arange(0, 18 * 5, 5)[None, :] + np.arange(6)[:, None] * 1440 + 550
    assert len(twins(q, t, np.arange(6), np.zeros(6, bool), 5, Counter())) == 3
    rows = []
    for i in range(2):
        time = 540 + 1440 * i + np.arange(480)
        y = np.tile([100, 101, 99, 100], (480, 1))
        rows.append(
            (
                "early",
                "X",
                "X1",
                i * 512,
                time,
                y,
                np.tile([100, 101, 99, 100], (96, 1)),
                None,
            )
        )
    a = split(panel(rows, 5, Counter()))
    assert a["slot"].shape == (79, 288) and np.max(abs(a["prev"])) == 0


def test_no_gain():
    v = blocked(np.zeros(50), np.ones(50), np.arange(50), np.arange(50))
    assert v["gain"] == v["low"] == v["high"] == 0
