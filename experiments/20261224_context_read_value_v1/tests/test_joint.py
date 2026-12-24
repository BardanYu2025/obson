import numpy as np

from src.arithmetic import batch, losses, result, minute
from src.capacity import scene, packed, load, answer, witness


def bars(x):
    return np.column_stack([np.arange(512), x])[None]


def test_preview_and_unread():
    a = scene(1, 1, -1, 0)
    b = scene(1, -1, -1, 0)
    x, y = batch(bars(a), 1), batch(bars(b), 1)
    np.testing.assert_array_equal(x[:, :5], y[:, :5])
    assert np.any(x[:, 5:] != y[:, 5:])
    p, q = packed(a, "ordered"), packed(b, "ordered")
    assert answer(p, 332) == -answer(q, 332)
    assert np.array_equal(load(p)[1][332], load(q)[1][332])


def test_truthful_scoring_held_fixed():
    x = scene(1, 1, -1, 0)
    y = x.copy()
    y[332, 1:3] += 1
    a, b = batch(bars(x), 1), batch(bars(y), 1)
    aa = a[a[:, 1] == 332][0]
    bb = b[b[:, 1] == 332][0]
    assert np.array_equal(aa[:7], bb[:7]) and aa[7] != bb[7]
    assert answer(packed(x, "ordered"), 332) == answer(packed(y, "ordered"), 332)
    x[331, 1] += 1
    assert 332 not in batch(bars(x), 1)[:, 1]


def test_two_sides_and_time():
    x = scene(1, 1, -1, 0)
    a = batch(bars(x), 1)
    b = batch(bars(scene(-1, 1, -1, 0)), 1)
    assert np.array_equal(a[:, :4], b[:, :4]) and (a[:, 4] != b[:, 4]).all()
    t = bars(x)
    t[:, 333:, 0] += 1
    assert 332 not in batch(t, 1)[:, 1]
    c = batch(bars(2 * x), 1)
    np.testing.assert_array_equal(a, c)


def test_analytic_shift():
    r = witness()
    assert r["by_shift"]["37"]["ordered"] < 1e-10
    assert abs(r["by_shift"]["37"]["static"] - 4) < 1e-5
    for n in [1, 2, 12, 256, 512]:
        x = scene(1, 1, -1, 0)[:n]
        blob = packed(x, "ordered")
        assert len(blob) == 16384
        assert abs(load(blob)[1] - x).max() < 1e-5


def test_tables_only_apply_old_decisions():
    sample = []
    for stage in range(3):
        for g in (0, 2):
            for s, t in [(0, 0), (0, 2), (2, 0), (2, 2)]:
                y = s - 1 if stage == 0 or g == 0 else t - 1
                if stage == 0:
                    t = s
                sample.append([len(sample), 350, 0, 0, g, s, t, y])
    panel = np.array(sample, float)
    stage = np.repeat(np.arange(3), 8)
    ids, counts, m = losses(panel, stage)
    assert (m[-8:, 5] == 0).all() and m[-8:, 4].mean() > 0
    p = panel.copy()
    p[-8:, -1] *= -1
    _, _, mm = losses(p, stage)
    np.testing.assert_array_equal(m[:, 8:], mm[:, 8:])
    t = np.arange(len(stage)) + minute("2021-03-05")
    r = result(panel, stage, t, np.repeat("A", len(t)))
    assert not r["eligible"] and not r["supports_order"]
    assert r["summary"]["errors"]["order"] == 0
    assert not result(panel[:8], stage, t, np.repeat("A", len(t)))["eligible"]
    assert not result(panel[:0], stage, t, np.repeat("A", len(t)))["eligible"]
