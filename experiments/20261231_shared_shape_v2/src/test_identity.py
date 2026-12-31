from decision import decision, ARMS
from copy import deepcopy
import pytest


def mock():
    rows = {}
    for kind in ARMS:
        value = 1.0 if kind == "B" else 0.35
        record = dict(avg=value, parallel=value, opposite=value, episode=[value] * 256)
        problem = dict(
            stored=record,
            raw=dict(avg=0.32),
            cheap=0.4,
            raw_abs=0.4,
            body=0.4,
            net_move=0.4,
            trend=0.4,
        )
        price = dict(
            mae=0.1, old=0.1, recent=0.1, p99=0.1, turn_recall=0.95, false=0.03
        )
        m = dict(
            new=deepcopy(problem),
            level=deepcopy(problem),
            price=price,
            wick_error=0.1,
            wick_spill=0.1,
        )
        m["level"]["cheap"] = 1.0
        record = dict(
            metrics=m,
            twins=dict(record=dict(direct=dict(same=value, reverse=value, avg=value))),
        )
        rows[kind] = dict(
            seed=873,
            initial="i",
            data="d",
            parent="p",
            parent_data="p",
            calibration_sha="w",
            params=1,
            prior={},
            trace={"1024": record},
        )
    return rows


def test_answer_is_not_a_competitor():
    data = mock()
    assert decision(data)["passed"]
    data["B"]["trace"]["1024"]["metrics"]["new"]["cheap"] = 1.0
    v = decision(data)
    assert not v["checks"]["new"] and v["checks"]["level"]


def test_other_scores_still_required():
    for key in ["body", "trend", "raw_abs", "net_move"]:
        q = mock()
        q["B"]["trace"]["1024"]["metrics"]["level"][key] = 0.98
        assert not decision(q)["passed"]


def test_no_advantage():
    q = mock()
    q["B"] = q["P"]
    assert not decision(q)["passed"]


def test_mismatch():
    q = mock()
    q["U"]["data"] = "unknown"
    with pytest.raises(ValueError):
        decision(q)
