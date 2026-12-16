import numpy as np
import pytest
from src import episode as e


def toy():
    times = np.arange(1024) + 8 * 1440
    bars = np.zeros(len(times) * 3, dtype=e.DT)
    bars["time"] = np.tile(times, 3)
    source = np.random.default_rng(55).integers(200, 300, (len(times), 4)).astype(float)
    source[:, 1] = source.max(1)
    source[:, 2] = source.min(1)
    bars["quote"][:, :4] = np.tile(source, (3, 1))
    runs = [
        ["c", code, 1, "train", i * len(times), len(times)]
        for i, code in enumerate("ABC")
    ]
    return bars, runs


def test_time_pair():
    bars, runs = toy()
    rows = e.timeline(runs, bars, "train")
    assert len(rows) == 2
    assert len(e.timeline(runs[:1], bars, "train")) == 0
    assert not e.timeline(runs, bars, "development")
    with pytest.raises(ValueError):
        e.timeline(runs, bars, "final")
    runs[0][0] = "lh"
    with pytest.raises(ValueError):
        e.timeline(runs, bars, "train")


def test_nonmatching_clock_not_filled():
    bars, runs = toy()
    bars["time"][1024 + 144 : 2048] += 1
    rows = e.timeline(runs[:2], bars, "train")
    assert len(rows) == 1
    assert rows[0][5] == 8 * 1440 + 145


def test_no_position_signal():
    x = np.ones((3, 16, 4))
    assert (e.successes(x, x) == 1 / 16).all()
    assert np.allclose(e.residual(np.arange(32) + 18), 0)


def test_price_invariance():
    bars, runs = toy()
    rows = e.timeline(runs, bars, "train")
    q, clock = e.extract(rows, bars)
    z = e.fields(q)
    np.testing.assert_allclose(
        z, e.fields(q * 2 + np.arange(32)[None, None, None, :, None] + 5)
    )
    moments = e.moment_map(z)
    r = e.test_panel(rows, bars, moments)
    for v in r["scores"].values():
        assert v["top1"] == 1.0 and v["time_scramble"] == 0
    assert not len(e.wrong_clock(rows, clock))
    assert len(e.wrong_clock(rows, np.stack([clock[0], clock[0] + 1440]))) == 2


def test_symmetry():
    bars, runs = toy()
    q, _ = e.extract(e.timeline(runs, bars, "train"), bars)
    q[0, 0, 0, 3, 0] += 3
    z = e.fields(q)
    np.testing.assert_allclose(
        e.moment_map(z)[3], e.moment_map(z[:, ::-1])[3], atol=1e-9
    )
