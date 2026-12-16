import numpy as np
from src.study import event, aligned, match, review, relations, panel, compressed


def demo():
    bars = np.empty(1023, dtype=[("x", "<f8", 7)])
    bars["x"][:, :4] = 100
    for i in range(8):
        j = 512 + i * 64 - 64
        bars["x"][j + 10, 1] = 105
        bars["x"][j + 10, 2] = 99
        bars["x"][j + 33, 1] = 105
        bars["x"][j + 40, 1] = 106
        bars["x"][j + 41 : j + 49, :4] = 106 if i % 2 else 99
    return bars


def test_event():
    bars = demo()
    x = bars["x"][448:512, :4][None]
    ok, t, h, y = event(x)
    assert ok.item() and t.item() == 40 and h.item() == 105 and y.sum() == 0
    z = x.copy()
    z[:, 40:, 1] = 105
    assert aligned(z)[1][0] == -1
    z[:, 55:, 1] = 106
    assert event(z)[1].item() == 55
    z[:, 55, 1] = 105
    assert not event(z)[0].item()


def test_snapshot_and_mirror():
    b = demo()
    s = panel(b, [("aa", 1, 0, 0)], False)
    assert len(match(s)) == 4
    assert (s["t"] == 40).all()
    assert all(len(f) == 8 for f in compressed(b, s))
    b["x"][:, :4] = 200 - b["x"][:, [0, 2, 1, 3]]
    t = panel(b, [("aa", 1, 0, 0)], True)
    assert np.array_equal(t["y"], s["y"])
    for a, c in zip(relations(s["x"]), relations(t["x"])):
        assert np.allclose(a, c)


def test_blind():
    b = demo()
    s = panel(b, [("aa", 1, 0, 0)], False)
    cal = panel(b, [("bb", j, 0, 0) for j in range(4)], False)
    result = review(b, cal, s)
    assert not result["gate"]["support"]
    assert result["measures"]["aligned_quotes"]["clean"][0] == 1
    assert len(result["paired_gain"]) == 9
    assert "measures" not in review(b, s, s)
    s["last"][s["y"] > 0] = 0.1
    assert len(match(s)) == 0
