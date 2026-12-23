import numpy as np
import pytest
from src.data import N, addresses, canonical, weights
from src.evaluate import measure, op_only, positions, wick_counts
from src.metrics import decide, paired, turn_table


def test_turn_polarity_and_missing():
    q = np.array([[20.0, 22.0, 20.0, 20.0, 20.0], [20.0, 18.0, 20.0, 20.0, 20.0]])
    t = np.ones(2)
    ok = q > 0
    yes = turn_table(q, q, ok, t)
    assert yes["all"]["hit"] == 2 and yes["flat"]["false"] == 0
    rev = turn_table(q, q[::-1], ok, t)
    assert (
        rev["all"]["inverted"] == 2
        and rev["all"]["recall"] == 0
        and rev["all"]["precision"] == 0
    )
    drawn = q.copy()
    drawn[:, 3] += 1
    assert turn_table(q, drawn, ok, t)["flat"]["false_count"] > 0
    missing = turn_table(q, q, ~ok, t)
    assert missing["all"]["recall"] == 0 and missing["flat"]["false_or_missing"] == 1


def test_price_denominators_and_age():
    q = np.full((3, 512, 4), 100.0)
    p = q.copy()
    p[0, :100] = np.nan
    p[1, 0, 1] += 1
    tick = np.array([0.2, 0.0, 0.1])
    a, per, ok = measure(q, p, np.array([412, 512, 512]), tick, True)
    assert a["short"] == 1 and a["length"] == 2 / 3 and not ok[0].any()
    assert a["distance"]["256-511"]["total"] == 3 * 256
    assert a["distance"]["0-0"]["joint"] == 2 / 3 and a["half_tick"] == 0.5
    assert a["age_success_newest_first"][-1] == 1 / 3
    assert a["turns"]["flat"]["false_or_missing"] == 1 / 3
    assert a["first"]["present"] == 2
    assert a["far"] == pytest.approx((256 + 255) / 768)
    p = q.copy()
    a, _, _ = measure(q, p, np.array([513, 512, 512]), tick, True)
    assert a["long"] == 1 and a["joint"] == 2 / 3 and a["available"] == 1
    for v in op_only(q, [0.0, 0.0]).values():
        np.testing.assert_equal(q, v)


def test_only_one_wick():
    row, i = positions(512, 648)
    assert np.bincount(i).min() == 40 and len(row) == 24381
    assert len(set(zip(row, i))) == len(i)
    for f, sign in ((1, 1), (2, -1)):
        x = np.ones((6, 16, 4)) * 100.0
        z = np.ones((6, 32))
        a = x.copy()
        a[:, 2, f] += sign
        a[1, 0, 0] += 0.5
        a[2, 2, f] -= 2 * sign
        a[3, 2, f] += sign
        a[4, 2, f] = x[4, 2, f]
        out = wick_counts(
            x, z, a, z + 0.1, np.arange(6) != 5, np.full(6, 2), f, np.full(6, sign)
        )
        np.testing.assert_equal(out[:, 1], [1, 0, 0, 0, 0, 0])
        assert out[1, 6] and out[2, 5] and out[3, 4] and out[4, 3] and out[5, 2]


def test_controls_and_weakest_position_gate():
    r = [[str(i), "contract", i, i // 2] for i in range(40)]
    assert weights(r)["effective"] == 20
    scores = {
        name: np.full((40, 3), s)
        for name, s in zip(
            ("model", "norm", "swap", "flat", "zero_step"), (0.9, 0.4, 0.6, 0.2, 0.4)
        )
    }
    p = paired(r, scores)
    np.testing.assert_allclose(p["q025_q975"], 0.3)
    t = dict(true=200, other=250, recall=0.91, false_or_missing=0.1)
    v = {
        "paired": p,
        "model": dict(
            length=0.99, joint=0.55, far=0.51, turns=dict(all=t, flat=t, one_tick=t)
        ),
    }
    support = {"full": weights(r), "tick": weights(r)}
    w = dict(required=True, min_count=20, worst_rate=0.6)
    report = dict(scores={"x": v}, interventions={"x": w})
    assert decide(report, support)["all_views_and_wick"]
    w["worst_rate"] = 0.49
    assert not decide(report, support)["all_views_and_wick"]
    w["worst_rate"] = 1.0
    w["min_count"] = 11
    assert not decide(report, support)["wick_support"]


def test_calendar_and_scope():
    assert (
        canonical(
            dict(
                exchange_id="CZCE",
                product_id="SF",
                instrument_id="CZCE.SF901",
                delivery_year=2019,
                delivery_month=1,
            )
        )
        == "CZCE.SF201901"
    )
    b = {"m": np.arange(8 * N)}
    runs = [
        ["rb", "ct", 1, "train", 0, 2 * N + 10],
        ["rb", "xx", 1, "calibration", 3 * N, N],
        ["rb", "xx", 1, "development", 4 * N, 2 * N],
        ["rb", "xx", 5, "development", 7 * N, N],
        ["IF", "xx", 1, "final", 7 * N, N],
    ]
    tr, cal, dev = addresses(b, runs)
    assert [r[2] for r in tr] == [0, N] and len(cal) == len(dev) == 1
    assert dev[0][2] in (4 * N, 5 * N)
    runs.append(["IF", "xx", 1, "train", 7 * N, N])
    with pytest.raises(ValueError):
        addresses(b, runs)
