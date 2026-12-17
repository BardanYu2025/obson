import numpy as np
from src.probes import observations, TIMES, fixed48, reference
from src.review import check_addresses, controls, measurements


def test_positions():
    x = observations(345, 13)
    check_addresses(x)
    for i in range(65):
        a = fixed48(x, i, "left")
        b = fixed48(x, i, "right")
        for k in a:
            np.testing.assert_array_equal(a[k], b[k])
    np.testing.assert_array_equal(controls(x, "left"), controls(x, "right"))


def test_frozen():
    x = observations(1109, 11)
    y = reference(x)["turn"]
    p = np.repeat(y[:, None], len(TIMES), axis=1)
    q = np.tile(np.array([1, -1]), (len(y), 2, 1))
    a, b = measurements(y, p, q)
    assert a["raw"] == 1 and b.all()
    wrong = np.mean(
        [measurements(np.roll(y, i, 0), p, q)[0]["raw"] for i in range(1, len(y))]
    )
    assert np.isclose(wrong, a["permuted"])
