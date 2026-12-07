import numpy as np
from src.prepare import aggregate, minute_scope


def test_calendar_roll_missing_minute_and_incomplete_bins():
    day = int(np.datetime64("2021-01-05", "D").astype(int))
    starts = np.r_[np.arange(540, 615), np.arange(630, 690), np.arange(810, 900)]
    t = np.concatenate([(day + i) * 1440 + starts for i in range(5)])
    v = np.tile([99.0, 102.0, 98.0, 100.0, 1.0, 50.0, 51.0], (len(t), 1))
    days = np.arange(day, day + 5)
    _, _, _, good, seg, _ = minute_scope(
        t, v, t, days, np.array([0, 0, 0, 1, 1]), "x", False
    )
    assert good.all() and len(np.unique(seg)) == 2
    j = 300
    bad = v.copy()
    bad[j] = [100, 100, 100, 100, 0, 5, 5]
    sc = minute_scope(t, bad, t, days, np.zeros(5), "x", False)
    assert not sc[3][j] and sc[4][j - 1] != sc[4][j + 1]
    mask = np.arange(len(t)) != j
    gap = minute_scope(t[mask], v[mask], t, days, np.zeros(5), "x", False)
    assert gap[4][j] != gap[4][j - 1]
    sc = minute_scope(t, v, t, days, np.zeros(5), "x", False)
    assert sum(len(z) for _, z in aggregate(t, v, sc, 1)) == len(t)
    assert not list(aggregate(t, v, sc, 60))
