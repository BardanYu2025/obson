"""No checkpoint or market data are loaded. Short artificial counterexamples only."""

import numpy as np
import pytest
from src.effects import edits, measures, legality
from src.trace import transfer, vectors, directions, SIGNS
from src.switches import design, check, intervention
from src.scoring import CONTROL, compare, rate, make_pairs, questions
from src.panels import nearest
from src.storage import locked, materialize
from src.identity import save, stamp
from src.data import Windows


def quotes(n, side):
    a = 512 - n // 2
    q = np.tile([98, 99, 97, 98], (4, 512, 1))
    q[:, [a - 1, a - 9, 511, 503], 1] = [
        [102, 108, 101, 105],
        [102, 108, 109, 111],
        [102, 108, 102, 105],
        [102, 108, 103, 106],
    ]
    if side < 0:
        q = 200 - q[:, :, [0, 2, 1, 3]]
    return q * 10000


@pytest.mark.parametrize("n", [96, 192, 384])
@pytest.mark.parametrize("side", [1, -1])
def test_real_relation_in_artificial_prices(n, side):
    q = quotes(n, side)
    ok, loc, m = design(q, n, side)
    assert ok.all() and np.array_equal(np.stack(list(m.values())), np.eye(4))
    same, ratio = check(q, loc, side, True)
    assert same.all() and not ratio.any()
    for i, j in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        y = intervention(q, loc, side, i, j, True)
        w = Windows(None, None, None, y / 10000, None)
        answer, _, _ = questions(w, n, side)
        assert answer[1] == 1 and answer[0] == (1 if (i, j) == (0, 1) else -1)
        assert legality(y).all()
        assert np.array_equal(np.sort(q, 1), np.sort(y, 1))


def test_no_double_counting_or_label_orientation():
    y = np.array([1, -1, 1, -1, 0, 1, -1, 1])
    trend = np.array([0, 0, 1, -1, 0, 1, 1, 0])
    p = np.array(list("aaaaabbb"))
    t = np.zeros_like(y)
    hard = make_pairs(y, trend, t, p, t, True)
    assert set(map(tuple, hard)) == {(0, 1), (5, 6)}
    assert (rate(y, hard) == 1).all() and (rate(-y, hard) == 0).all()
    assert (rate(t, hard) == 0.5).all()
    assert len(make_pairs(y, trend, t, p, np.arange(len(y)), False)) == 0


def test_pair_budget_and_block_floor():
    b = np.repeat(np.arange(25), 4)
    d = {k: np.full(len(b), 0.5) for k in CONTROL}
    d["joint"] = np.ones(len(b))
    assert compare([(b, d)] * 6, b)["passed"]
    assert not compare([(b * 0, d)] * 6, b * 0)["passed"]
    assert not compare([(b, {**d, "sum": d["joint"]})] * 6, b)["passed"]
    assert not compare([(b[:0], {k: v[:0] for k, v in d.items()})] * 6, b)["passed"]
    with pytest.raises(ValueError):
        compare([(b, d)] * 5, b)


def test_raw_additive_null_and_signed_hinge():
    c = np.array([[[102, 101], [102, 105], [108, 101], [108, 105]]], float)
    assert not directions(c)["joint"].any()
    r = np.maximum(c[:, :, 1] - c[:, :, 0], 0)
    z = np.concatenate([c, r[:, :, None]], 2)
    assert np.array_equal(vectors(z)["joint"], [[0, 0, 3]])
    assert np.array_equal(directions(z)["joint"], [[0, 0, 1]])
    assert np.array_equal(
        transfer(np.eye(3), np.array(list("abb")), np.array(["a"])), [[0, 0.5, 0.5]]
    )
    with pytest.raises(ValueError):
        transfer(np.eye(3), np.array(list("aaa")), np.array(["a"]))


def test_dose_equal_energy_and_exact_other_three():
    rng = np.random.default_rng(3)
    z = rng.normal(size=(3, 4, 4096)).astype("f4")
    z[:, :, :3] = [512, 100, 3]
    v = rng.normal(size=(3, 4093))
    ab = list(edits(z, v, -v, rng))
    assert len(ab) == 8
    for i, (y, e) in enumerate(ab):
        assert np.array_equal(y[:, :, :3], z[:, :, :3])
        scale = 0 if i == 0 else 0.5 if i == 6 else 1
        np.testing.assert_allclose(e, ab[1][1] * scale, rtol=1e-6)
    for i in range(4):
        rest = z[:, :, 3:].astype("f8").copy()
        rest[:, i] = 0
        target = -SIGNS[i] * (rest * SIGNS[None, :, None]).sum(1)
        np.testing.assert_array_equal(ab[1][0][:, i, 3:], target.astype("f4"))
    np.testing.assert_allclose((ab[-1][0] + ab[-3][0]) / 2, z, atol=1e-6)
    assert np.allclose(list(edits(z, v * 0, v, rng))[-1][1], 0)


def test_invalid_cannot_be_repaired():
    from src.effects import METRICS

    truth = quotes(96, 1)[:1] / 1e4
    bad = truth.copy()
    bad[:, 5, 1] = 94
    v = measures(
        None,
        np.ones((1, 4096)),
        bad,
        truth,
        np.ones(1),
        np.array([[463, 455, 511, 503]]),
        96,
        1,
        [0],
    )
    x = dict(zip(METRICS, v[0], strict=True))
    assert x["valid"] == x["grid_valid"] == 0
    assert (
        np.isnan(x["cycle"])
        and x["joint_tick"] == 511 / 512
        and np.isnan(x["truth_turn_recall"])
    )


def test_lock_and_storage(tmp_path):
    p = tmp_path / "one.npz"
    r = materialize(p, "test", lambda: dict(a=np.ones(5)))
    assert materialize(p, "test", lambda: 1 / 0) == r
    with pytest.raises(ValueError):
        materialize(p, "different", lambda: 1 / 0)
    p.write_bytes(b"wrong")
    with pytest.raises(ValueError):
        materialize(p, "test", lambda: 1 / 0)
    save(tmp_path / "plan.json", dict(contract={"a": 2}))
    save(tmp_path / "plan-receipt.json", stamp(tmp_path / "plan.json"))
    with pytest.raises(ValueError):
        locked(tmp_path, {"a": 3})


def test_match_product_no_reuse():
    x = np.array([1, 2, 3, 3, 2, 1])[:, None]
    p = np.array(list("abb bba".replace(" ", "")))
    mask = np.arange(6) < 3
    np.testing.assert_array_equal(nearest(x, p, mask, ~mask), [0, 1, 2, 5, 4, 3])


@pytest.mark.parametrize("side", [1, -1])
def test_facts_have_correct_early_and_late_orientation(side):
    from src.scoring import facts, section

    q = quotes(192, side).astype(float) / 1e4
    w = Windows(np.array(["ab"] * 4), np.zeros(4), np.zeros(4), q, np.ones(4))
    # Give both local regions different prices in every example.
    k = 512 - 96
    q[:, k - 1, 1 if side == 1 else 2] += side * np.arange(4)
    q[:, 511, 1 if side == 1 else 2] += side * np.arange(4) * 10
    a, b = section(q, 192, side)
    scores = {
        p + k: val
        for p in ("", "raw_", "zero_")
        for k, val in zip(("early", "late"), (-a.max(1), b.max(1)), strict=True)
    }
    row = facts(w, 192, side, scores, np.zeros(4), np.zeros(4))
    for key, obj in row.items():
        assert obj["count"] == 2 and obj["rates"][key]["mean"] == 1


def test_weak_donors_are_zero_not_dropped():
    from src.trace import reference_queries
    from types import SimpleNamespace

    q = np.ones((4, 4, 3))
    q[:, 1, 1] = 4
    v = reference_queries(q, SimpleNamespace(count=2), np.array([1, 0, 0, 1]))
    np.testing.assert_array_equal(v["joint"], [[0, 1, 0], [0, 0, 0]])
    np.testing.assert_array_equal(v["placebo"], [[0, 0, 0], [0, 1, 0]])
    np.testing.assert_array_equal(
        transfer(v["joint"], np.array(["a", "b"]), np.array(["c"])), [[0, 0.5, 0]]
    )
