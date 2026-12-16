"""Full paired pipeline on synthetic bars only, including a simulated process death."""

import numpy as np
import pytest
import torch
from pathlib import Path
from src import cli, delivery, evaluate, train, data, pack, score
from src.identity import CFG, read, check
from src.pool import addresses
from src.calendar import trading_calendar, boundaries
from src.facts import entries, revision


def test_schedule(monkeypatch):
    runs = [
        (k, k, p, part, i * 1000, 550)
        for i, (k, p, part) in enumerate(
            (k, p, part)
            for k in ("a", "b", "c")
            for p in CFG["periods"]
            for part in ("train", "development")
        )
    ]
    a, c = data.schedule(runs)
    b, _ = data.schedule(runs)
    assert np.array_equal(a, b) and a.shape == (4096, 96)
    for r, p in enumerate(CFG["periods"]):
        ids = a[:, 32 * r : 32 * (r + 1)] // 1000
        assert np.all(ids % 6 == r * 2) and (a % 1000).max() <= 37
        assert np.ptp(list(c[str(p)].values())) <= 1
    with pytest.raises(ValueError):
        data.schedule([])


def test_clock_boundaries_and_selection():
    days = np.array([10, 13, 14])
    t = np.array([10 * 1440 + 1260, 11 * 1440 + 30, 13 * 1440 + 580])
    day, r = trading_calendar(t, days, np.arange(3))
    assert (day == 13).all() and (r == 1).all()
    close = np.array([13 * 1440 + 689, 13 * 1440 + 810])
    assert boundaries(close, close, days, False, np.ones(2, bool))[2][1]
    assert not boundaries(close, close, days, False, np.array([False, True]))[2][1]
    bars = np.zeros(1539, dtype=data.DT)
    bars["m"] = np.tile(np.arange(513), 3)
    runs = [
        ("a", "a1", 1, "development", 0, 513),
        ("a", "a2", 1, "development", 513, 513),
        ("a", "a3", 1, "final", 1026, 513),
    ]
    assert len(addresses(runs, bars, 1, "development")) == 1
    with pytest.raises(ValueError):
        addresses(runs, bars, 1, "final")
    with pytest.raises(ValueError):
        addresses([("lh", "lh1", 1, "development", 0, 513)], bars, 1, "development")


def test_exact_shared_history_and_three_held_out():
    assert CFG["scales"] == [1, 2, 4, 8]
    series = np.ones((1, 513))
    series[:, 30:33] = 4
    series[:, 511:] = [5, 2]
    assert revision(series[:, :512], series[:, 1:], 3) == 1
    series[:, 0] = 100
    assert revision(series[:, :512], series[:, 1:], 3) == 1
    with pytest.raises(ValueError):
        revision(series[:, :512], series[:, 1:] + 1, 3)


def test_specialist_matches_naive_on_all_spans():
    q = np.random.default_rng(4321).integers(0, 4, size=(50, 512))
    fields = score.specialist(q).reshape(len(q), 32, 2, 4)
    for i in range(32):
        start = max(511 - 16 * (i + 1), 0)
        for j, side in enumerate((1, -1)):
            for m, k in enumerate((1, 2, 4, 8)):
                np.testing.assert_array_equal(
                    fields[:, i, j, m],
                    entries(side * q[:, start:-1], side * q[:, -1], k),
                )


def test_hard_matches_unknown_direction_and_not_counting_twice():
    d = dict(
        y=np.array([-1, -1, 1, 1, 0]),
        known=np.zeros((5, 4)),
        direction=np.array([1, 1, 1, -1, 1]),
    )
    assert score.hard_pairs(d).tolist() == [[0, 2]]
    d["known"][2, 0] = 1
    assert score.hard_pairs(d).shape == (0, 2)


def test_macro_cuts_bootstrap():
    y = np.tile([-3.0, 0, 4], 27)
    assert score.macro(y, np.tile([-0.5, 0.49, 0.5], 27))[0] == 1
    cols = {k + "_pred": -y for k in ["first", "current_zero", "price", "dedicated"]}
    cols["current_pred"] = y
    block = np.repeat(np.arange(27), 3)
    first = score.bootstrap(y, block, cols)
    assert first == score.bootstrap(y, block, cols) and np.allclose(
        first["price"], 2 / 3
    )
    with pytest.raises(ValueError):
        score.bootstrap(y, block % 26, cols)


def test_gates_both_seeds_and_terminal_only():
    controls = ("first", "current_zero", "price", "dedicated")
    metrics = {k: dict(macro=0.5, single_mae=1.0) for k in controls}
    metrics.update(
        current=dict(macro=0.6, single_mae=0.95, hard=0.56), wrong=dict(direction=0.5)
    )
    intervals = {k: [0.01, 0.04] for k in controls}
    check = score.verdict(metrics, intervals, True)
    assert check["exceeds_specific"]
    metrics["current"]["hard"] = 0.55
    partial = score.verdict(metrics, intervals, True)
    assert partial["passed"] and not partial["exceeds_specific"]
    intervals["first"][0] = 0
    bad = score.verdict(metrics, intervals, True)
    assert not bad["passed"]

    def report(d):
        return dict(periods={"1": {"decision": d}})

    assert (
        evaluate.decide({42: report(check), 43: report(bad)})["scope"] == "stop_recipe"
    )
    with pytest.raises(ValueError):
        evaluate.decide({42: report(check)})
    with pytest.raises(ValueError, match="terminal"):
        evaluate.evaluate(
            train.Pair(42, torch.device("cpu")), None, None, None, None, None
        )


def test_archive_checks(tmp_path):
    sample = tmp_path / "a"
    sample.write_bytes(b"test")
    path = tmp_path / "p.tar.gz"
    receipt = pack.pack(path, {"a": sample})
    pack.unpack(path, receipt, tmp_path / "new")
    assert (tmp_path / "new/a").read_bytes() == sample.read_bytes()
    path.write_bytes(b"wrong")
    with pytest.raises(ValueError):
        pack.unpack(path, receipt, tmp_path / "other")


def test_disposable_interrupt_resume_full_evaluation(tmp_path, monkeypatch):
    # Substitute only hardware, external data and release identity at the process boundary.
    device = torch.device("cpu")
    monkeypatch.setattr(cli, "device_setup", lambda: device)
    monkeypatch.setattr(cli, "source", lambda dev: dict(release="unit"))
    for mod in (cli, delivery):
        monkeypatch.setattr(mod, "release", lambda: "unit")
    monkeypatch.setattr(delivery, "inventory", lambda: {})
    for name in ("reset_peak_memory_stats", "synchronize", "max_memory_reserved"):
        monkeypatch.setattr(torch.cuda, name, lambda *args: 0)
    for name, n in dict(
        updates=4, warmup=1, preflight_updates=2, checkpoint=2, draws=30
    ).items():
        monkeypatch.setitem(CFG, name, n)
    n = 384
    rng = np.random.default_rng(775)
    c = 20000.0 + rng.integers(-9, 10, (n, 513)).cumsum(1)
    o = c + rng.integers(-3, 4, c.shape)
    q = np.stack([o, np.maximum(o, c) + 1, np.minimum(o, c) - 2, c], 2)
    bars = np.zeros(n * 513, dtype=data.DT)
    bars["x"][:, :4] = q.reshape(-1, 4)
    ix = np.arange(n) * 513
    table = np.stack([rng.permutation(ix[:96]) for _ in range(4)])
    exposure = dict(schedule=data.digest(table))
    monkeypatch.setitem(cli.SOURCE, "exposure", exposure)
    seq = [("abc", i % 27, int(offset), 0, 0) for i, offset in enumerate(ix)]
    panel = {("calibration", 1): seq[96:192]}
    panel.update({("development", p): seq[192:] for p in CFG["periods"]})
    monkeypatch.setattr(cli, "market", lambda work: ([], bars))
    monkeypatch.setattr(cli, "exposures", lambda *a: (table, panel, exposure))
    monkeypatch.setattr(evaluate, "panel_cert", lambda d, *a: data.digest(d["y"]))
    restored = []

    def restore(args, **kw):
        root = Path(args[-1])
        delivery.restore_core(root, device)
        restored.append(root)

    monkeypatch.setattr(delivery.subprocess, "run", restore)
    w = tmp_path
    with pytest.raises(ValueError, match="preflight"):
        cli.execute(w, "run")
    cli.execute(w, "preflight")
    assert len(restored) == 2 and not list(w.glob("seed-*"))
    cli.execute(w, "preflight")
    assert len(restored) == 2
    original = train.Pair.advance

    def halt(pair, *a, **kw):
        if pair.seed == 42 and pair.step == 3:
            raise KeyboardInterrupt
        return original(pair, *a, **kw)

    monkeypatch.setattr(train.Pair, "advance", halt)
    with pytest.raises(KeyboardInterrupt):
        cli.execute(w, "run")
    assert read(w / "seed-42/latest.json")["step"] == 2
    delivery.preserve(w, "run", KeyboardInterrupt())
    assert list((w / "download").glob("interrupted-*/partial.tar.gz.json"))
    monkeypatch.setattr(train.Pair, "advance", original)
    cli.execute(w, "run")
    cli.execute(w, "run")
    assert len(restored) == 4
    done = read(w / "complete.json")
    assert not done["decision"]["final_holdout_opened"]
    for seed in (42, 43):
        assert read(w / f"seed-{seed}/latest.json")["step"] == 4
        check(w / f"download/reference-pair-{seed}.tar.gz", done["archives"][str(seed)])
        assert np.load(w / f"review/train-{seed}.npz")["terms"].shape == (4, 2, 10)
    check(w / "download/reference-review.tar.gz", done["review"])
    (w / "plan.json").write_text("{}")
    with pytest.raises(ValueError):
        delivery.verify_plan(w)
