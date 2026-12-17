import torch
import numpy as np
import pytest
from src.memory import MODES
from src.targets import Tasks, samples, path, shifted
from src.screen import (
    events,
    score,
    evaluate,
    history,
    labels,
    turn_for,
    price_cost,
    view,
)

from src.run import step, restore

torch.set_num_threads(2)


def test_all_shifts():
    x = torch.randn(4, 512, dtype=torch.double)
    a = shifted(x, torch.zeros_like(x))
    # independent: explicit support, kernel and convolution
    terms = []
    for k in range(1, 10):
        size = 2**k
        wave = np.repeat([1.0, -1.0], size // 2) / np.sqrt(size)
        y = np.stack([np.convolve(v, wave) for v in x.numpy()])
        terms.append(np.where(abs(y) < 1, y**2 * 0.5, abs(y) - 0.5).sum() / x.numel())
    z = x.sum(1) / 512**0.5
    terms.append(torch.nn.functional.smooth_l1_loss(z, z * 0).item())
    assert abs(np.mean(terms) - a.item()) < 1.0e-12
    assert a > 0 and path(x, x) == shifted(x, x) == 0
    assert price_cost().shape == (2, 511)


def test_score_and_clock():
    x = history(859, 15, 575)[0].numpy()
    y = labels(x)
    forecast = turn_for(
        np.lib.stride_tricks.sliding_window_view(x[..., 0] + x[..., 1], 512, axis=1)
    )
    assert np.array_equal(forecast, np.repeat(y[:, None], 64, 1))
    result = events(y, forecast)
    for k in ("main", "pair", "nearby", "seam"):
        assert score(result[k].sum(0)) == 1
    assert np.all(result["flips"] == 0)
    assert score(events(y, -forecast)["pair"].sum(0)) == 0
    assert score(events(y, forecast * 0)["pair"].sum(0)) == 0


@pytest.mark.parametrize("name", MODES)
def test_isolated(name):
    torch.manual_seed(134)
    cfg = dict(d=16, heads=2)
    net = Tasks(**cfg)
    data = samples(np.random.default_rng(19), 4)
    opt = torch.optim.AdamW(net.parameters())
    step(net, opt, data, name, True)
    assert restore(net, opt, data[1], name, cfg)["equal"]
    with torch.no_grad():
        x = history(1212, 2, 575)[0]
        seq = net.encode(x, name, stream=True)
        for k in (0, 2, 31, 32, 63):
            torch.testing.assert_close(seq[:, k], net.encode(x[:, k : k + 512], name))
        changed = x.clone()
        changed[:, :63] = 100
        changed[:, 63, 0] = 500
        assert torch.equal(seq[:, -1], net.encode(changed, name, stream=True)[:, -1])
        future = x.clone()
        future[:, 512:] = 100
        assert torch.equal(seq[:, 0], net.encode(future, name, stream=True)[:, 0])
        mask = torch.ones(2, 512, dtype=torch.bool)
        mask[:, 255:259] = False
        x = x[:, :512]
        z = net.encode(x, name, mask)
        x[:, 255:259] = 500
        x[:, 259, 0] = 100
        assert torch.equal(z, net.encode(x, name, mask))
    sets = (history(231, 32, 512)[0], *history(232, 24, 512), history(233, 32, 575)[0])
    assert np.isfinite(view(evaluate(net, name, sets, True))["read"]["main"])


def test_four_initial():
    torch.manual_seed(101)
    net = Tasks(d=16, heads=2)
    old, now, twin, mask = samples(np.random.default_rng(9), 2)
    ref = net.encode(now, "base")
    vals = [net((old, now, twin, mask), m) for m in MODES]
    for m, v in zip(MODES, vals):
        assert torch.equal(net.encode(now, m), ref)
        assert torch.equal(v[1:], vals[0][1:])


def test_rank_map():
    from src.run import rank_check

    data = rank_check()
    for row in data["rows"]:
        assert row["48"]["norm"] > 0 and row["512"]["upstream"] > 0


def test_workers_end_to_end(monkeypatch, tmp_path):
    from src import run

    monkeypatch.setattr(run, "STEPS", 2)
    monkeypatch.setattr(run, "SEEDS", (31,))
    monkeypatch.setattr(run, "BASE", tmp_path)
    monkeypatch.setattr(run, "ready", lambda n: "synthetic-test")
    monkeypatch.setattr(
        run,
        "sample",
        lambda: (
            history(501, 48, 512)[0],
            *history(502, 24, 512),
            history(503, 32, 575)[0],
        ),
    )
    rows = [run.trial((31, m)) for m in MODES]
    result = run.comparisons(rows)
    assert len(result["31"]["both-base"]["main"]) == 3
