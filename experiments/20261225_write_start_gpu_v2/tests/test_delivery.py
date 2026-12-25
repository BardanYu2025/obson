import numpy as np
import pytest
from src import cli
from src.batches import chunks
from src.identity import CFG, save, stamp, read
from src.train import rate
from src.evaluate import exposure
from src.calendar import trading_calendar, boundaries
from src.storage import load


def test_weekend_and_blocked_gap():
    days = np.array([1, 4, 5])
    times = np.array([1440 + 899, 1440 + 1260, 2880 + 10, 4 * 1440 + 540])
    trade, regime = trading_calendar(times, days, np.arange(3))
    np.testing.assert_array_equal(trade, [1, 4, 4, 4])
    np.testing.assert_array_equal(regime, [0, 1, 1, 1])
    _, _, ok = boundaries(
        times, times, days, False, np.array([True, True, False, True])
    )
    assert ok.tolist() == [False, True, False, False]


def test_effective_batch():
    rows = np.array([[8, 1, 0], [60, 8, 0], [100, 16, 0], [150, 11, 1], [300, 17, 2]])
    tape = np.broadcast_to(10000 * np.arange(700)[:, None], (700, 5))
    items = {}
    for q, lens, _ in chunks(tape, rows, 512):
        for i, n in enumerate(lens):
            items[n] = q[i, -n:, 0]
    for u, n, _ in rows:
        np.testing.assert_array_equal(items[n], u + np.arange(n))
    import hashlib

    r = dict(
        address=hashlib.sha256(rows.astype("<i8").tobytes()).hexdigest(),
        step=1,
        windows=5,
        lr=rate(1),
        fields=7 * 53 - 5,
        bars=53,
    )
    cli.confirm_step(r, rows, 1)
    with pytest.raises(AssertionError):
        cli.confirm_step(r, rows[::-1], 1)
    assert exposure([r]) != exposure([dict(r, bars=54)])


def test_session_dry_operator(tmp_path, monkeypatch):
    # Real command loop, checkpoints, proof and terminal scoring are covered separately.
    import torch
    from src import storage

    fake = np.array([[0, 12, 0], [12, 11, 2]])
    plan = dict(steps=2, budget=2048, starts={}, pilots={})
    monkeypatch.setitem(CFG, "steps", 2)
    monkeypatch.setitem(CFG, "epochs", 1)
    monkeypatch.setattr(cli, "points", lambda: {0, 1, 2})
    monkeypatch.setattr(cli, "epoch", lambda *a: [fake, fake[::-1].copy()])
    monkeypatch.setattr(cli, "monitor_data", lambda *a: None)
    monkeypatch.setattr(
        cli, "monitor", lambda *a: {"views": {"1-512": {"mae": [1.0, 2.0, 3.0]}}}
    )
    monkeypatch.setattr(cli, "proof", lambda *a: None)
    monkeypatch.setattr(
        cli, "evaluate", lambda n, z, d, f: save(f / "result.json", {"out": True})
    )
    monkeypatch.setattr(
        cli,
        "export",
        lambda w, f, s, a: storage.package(
            w / "download" / f"write-start-{s}-{a}.tar.gz",
            {"learning.json": f / "learning.json"},
        ),
    )
    monkeypatch.setattr(cli, "compare", lambda *a: dict(relative=False))
    monkeypatch.setattr(cli, "addresses", lambda *a: fake)
    for s in CFG["seeds"]:
        plan["starts"][str(s)] = dict(addresses=fake.tolist(), init={})
        assert cli.points() == {0, 1, 2}
        storage.write(tmp_path / f"start-{s}.pt", {})
    monkeypatch.setattr(cli, "certify", lambda *a: {"addresses": fake.tolist()})
    monkeypatch.setattr(cli, "load", load)
    monkeypatch.setattr(cli, "start", lambda *a: (torch.nn.Linear(1, 1), {}))
    # Change the test-only lookup, keeping the actual arm exposure comparison.
    old_read = cli.read

    def readfixture(p):
        if p.name == "coverage.json":
            return dict(total_per_seed=dict(full=0, cold=4, total_fields=318, valid=46))
        if p.name == "orders.json":
            return {
                str(s): [cli.address_hash([fake, fake[::-1].copy()])]
                for s in CFG["seeds"]
            }
        return old_read(p)

    monkeypatch.setattr(cli, "read", readfixture)
    import hashlib

    updates = []

    def step(n, o, d, r, b, k, a):
        updates.append(k)
        if len(updates) == 2:
            raise InterruptedError("fixture")
        return dict(
            address=hashlib.sha256(r.astype("<i8").tobytes()).hexdigest(),
            step=k,
            windows=2,
            lr=rate(k),
            fields=159,
            bars=23,
            loss=[1.0, 1.0],
            gradient=[1.0, 1.0],
        )

    monkeypatch.setattr(cli, "update", step)
    save(tmp_path / "incident.json", {"passed": True})
    save(tmp_path / "plan.json", plan)
    save(tmp_path / "plan-receipt.json", stamp(tmp_path / "plan.json"))
    with pytest.raises(InterruptedError):
        cli.run(tmp_path, None, None, plan)
    cli.run(tmp_path, None, None, plan)
    cli.run(tmp_path, None, None, plan)
    assert updates == [1, 2, 2, 1, 2, 1, 2, 1, 2]
    assert len(read(tmp_path / "complete.json")["archives"]) == 5
    assert not read(tmp_path / "comparison.json")["replace_start"]
