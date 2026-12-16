"""Synthetic quotes only."""

import numpy as np
import pytest
from src.state import Ring, decode, direct, edges, raw_target, snapshot, witness
from src.study import (
    assess,
    features,
    matched,
    prompts,
    qualification,
    ranking,
    samples,
    summarize,
    timeline,
)


def wave():
    c = np.full(64, 1300000)
    c[[10, 24, 42]] = [1500000, 1100000, 1400000]
    return c[:, None].repeat(4, axis=1)


def test_event_sign_and_tie():
    x = wave()
    y, t, k, r = raw_target(np.stack([x, x[::-1]]))
    assert y.tolist() == [1, -1] and k.all() and r.all()
    assert t.tolist() == [[10, 24, 42], [21, 39, 53]]
    x[9] = x[10]
    assert raw_target(x[None])[1][0, 0] == 9
    x[42] = x[10]
    assert not raw_target(x[None])[2][0]


def test_read_only_inside():
    x = np.full((1, 512, 4), 1300000)
    x[:, 321:385] = wave()
    for phase in range(4):
        z = snapshot(x, phase)
        assert z.nbytes == 512
        h, low_series = decode(z, phase, 127)
        ans, pos, _ = witness(h, low_series)
        assert ans.tolist() == [1] and pos.tolist() == [[10, 24, 42]]
        with pytest.raises(ValueError):
            decode(z, phase, 449)
    h, low_series = direct(x, 127, "close")
    assert witness(h, low_series)[0].item() == 1


def test_stream():
    rng = np.random.default_rng(522)
    x = np.sort(rng.integers(1000000, 1005000, size=(1023, 4)), axis=1)[:, [1, 3, 0, 2]]
    ring = Ring(2)
    for t, b in enumerate(x, 1):
        z = ring.append(b)
        assert np.array_equal(z, snapshot(x[None, :t], (t + 2) % 4)[0])
    y = x.copy()
    y[:-512] *= 100
    assert np.array_equal(z, snapshot(y[None], 1)[0])
    target = snapshot(y[None, :770], 0)
    y[770:] *= 7
    assert np.array_equal(target, snapshot(y[None, :770], 0))
    assert np.all(snapshot(y[None, :1], 3)[:, 1:] == 0)


def test_interior():
    for t in range(512, 516):

        def groups(n):
            c = edges(512, n % 4) + n - 512
            return set(zip(c[:-1], c[1:]))

        assert len(groups(t) & groups(t + 1)) >= 126
    x = np.full((1, 512, 4), 10000)
    for mode in ["close", "pair", "nibbles"]:
        h, low_series = direct(x, 0, mode)
        assert witness(h, low_series)[0].item() == 0
        assert all(np.isfinite(z).all() for z in features(h, low_series).values())


def test_parents_and_leakage():
    b = np.zeros(5000, dtype=[("m", "<i4"), ("x", "<f8", 7)])
    b["m"] = np.arange(5000)
    b["x"][:, :4] = 130.0
    b["x"][448:512, :4] = wave() / 10000
    b["x"][512:576, :4] = wave()[::-1] / 10000
    runs = [
        ["aa", "A", 1, "development", 0, 2046],
        ["aa", "B", 1, "development", 400, 1023],
        ["aa", "C", 1, "final", 3200, 1700],
    ]
    with pytest.raises(ValueError):
        timeline(runs, b, 1, "final")
    addr, info = timeline(runs, b, 1, "development")
    assert info["parents"] == 2 and [x[2] for x in addr] == [0, 1023]
    s = samples(b, addr)
    assert len(s["y"]) == 2
    assert assess(b, s, None, False)["anchored"]["all_correct"][0] == 1
    assert qualification(summarize(s), {})["eligible"] is False


def test_exemplar_rank():
    s = dict(
        pr=np.full(2, "foo"),
        blk=np.ones(2),
        shape=np.zeros((2, 8)),
        robust=np.ones(2, bool),
        y=np.array([1, -1]),
    )
    cal = dict(pr=np.full(32, "bar"), y=np.repeat([1, -1], 16))
    pairs = matched(s)
    assert len(pairs) == 1
    ask = prompts(cal, s, pairs)
    out = ranking(
        s, pairs, ask, np.eye(2).repeat(16, 0), np.eye(2), np.array([True, False])
    )
    assert (
        out["clean"][0] == 1
        and out["noise"][0] == 1
        and out["clean_with_times"][0] == 0
    )
    cal["pr"][:] = "foo"
    assert prompts(cal, s, pairs) is None
    assert (
        ranking(
            s, pairs, ask, np.eye(2).repeat(16, 0), np.ones((2, 2)), np.ones(2, bool)
        )["clean"][0]
        == 0.5
    )
