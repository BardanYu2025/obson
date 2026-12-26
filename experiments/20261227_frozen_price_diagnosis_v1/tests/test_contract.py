import numpy as np
from src.identity import ROOT, read, CFG, sha
from src.probes import KINDS, new
from src.preflight import estimate
from src.verify import PARENTS
from src.design import digest
import torch


def test_bound_protocol():
    assert (
        sha(ROOT / "src/model.py")
        == "4755db704385fa07b6294e80100d499a565e7f6bd1cf0b8db67a89e8ce5f64c3"
    )
    assert set(PARENTS["arms"]) == {"873-A", "873-B", "874-A"}
    assert PARENTS["arms"]["873-A"]["exposure"] == PARENTS["arms"]["873-B"]["exposure"]
    assert digest(read(ROOT / "configs/orders.json")) == PARENTS["orders"]
    assert all(len(v["export"]["sha256"]) == 64 for v in PARENTS["arms"].values())
    assert CFG["targets"] == [464, 76, 512] and CFG["steps"] == 17661
    for k, n in zip(CFG["periods"], [11620, 1797, 431]):
        pairs = np.array(read(ROOT / "configs/addresses.json")[str(k)])
        assert pairs.shape == (n, 2) and all(len(np.unique(a)) == n for a in pairs.T)


def test_times_and_budget():
    stats = {
        str(k): dict(train=1, dev=1, train_shift=5, development_shift=5)
        for k in (1, 5, 15)
    }
    p = {a: dict(read90=1.0, initial90=0.5, trace=2.0, peak=5.0) for a in CFG["arms"]}
    result = estimate(stats, p, dict.fromkeys(KINDS, 1.0))
    assert result["forward_counts"] == [9, 60, 6144, 43158]
    assert result["arm_seconds"]["873-A"]["probes"] == 3 * 2 * 24 * (5 * 14 + 6 * 26)
    assert [
        sum(p.numel() for p in new(k, 71, torch.device("cpu")).parameters())
        for k in KINDS
    ][:2] == [12378, 264259]


def test_constant_position(monkeypatch):
    from src import location

    def read(net, q):
        assert np.array_equal(q[:, 0], q[:, -1])
        p = q.copy()
        p[:, 463, 2] -= 1.0
        return dict(model=p)

    monkeypatch.setattr(location, "read_batch", read)
    assert location.repeated_candles(None)["worst_slot_one_based"] == [464] * 3


def test_complete_orchestration(monkeypatch, tmp_path):
    """No market files, parent parameters, or CUDA calls in this CLI contract check."""
    from types import SimpleNamespace
    from src import cli
    from src.identity import save

    root = tmp_path / "code"
    root.mkdir()
    for name in ["publication.json", "delivery-ticks.json", "release.json"]:
        save(root / name, dict(files={}))
    monkeypatch.setattr(cli, "ROOT", root)
    monkeypatch.setattr(cli, "setup", lambda: ("cpu", {}))
    monkeypatch.setattr(cli, "inputs", lambda: None)
    monkeypatch.setattr(cli, "offline_ticks", lambda: None)
    monkeypatch.setattr(
        cli,
        "Data",
        lambda *args: SimpleNamespace(
            full={("train", 1): [0] * 4}, arrays=lambda x: (x, None)
        ),
    )
    monkeypatch.setattr(
        cli,
        "design",
        lambda d: (
            {k: {"tick_train": [0]} for k in CFG["periods"]},
            {"identity": CFG["design"]},
        ),
    )

    def fake_contents(arm, load_native):
        return {
            k: b""
            for k in [
                "public.pt",
                "proof.pt",
                "start.pt",
                "scores/native-1.npz",
                "scores/native-5.npz",
                "scores/native-15.npz",
            ]
        }

    monkeypatch.setattr(cli, "contents", fake_contents)
    monkeypatch.setattr(
        cli, "restore", lambda a, *args: (a, None, dict(trained=a, initial=a))
    )
    monkeypatch.setattr(cli, "unchanged", lambda *args: None)
    monkeypatch.setattr(cli, "pilot", lambda *args: {})
    monkeypatch.setattr(cli, "probe_pilot", lambda *args: {})
    monkeypatch.setattr(
        cli,
        "estimate",
        lambda *args: dict(peak_gib=2.0, compute_minutes=1.0, guarded_minutes=4.0),
    )
    monkeypatch.setattr(cli, "prices", lambda net, data, k, *args: dict(gaps=[net, k]))
    monkeypatch.setattr(cli, "position", lambda *args: {})
    monkeypatch.setattr(cli, "repeated_candles", lambda *args: {})
    monkeypatch.setattr(cli, "semantic", lambda n, z, d, q, f: dict(net=n, quartet=q))
    work = tmp_path / "work"
    work.mkdir()
    cli.execute(work, "preflight")
    assert not (work / "complete.json").exists()
    cli.execute(work, "run")
    complete = read(work / "complete.json")
    assert len(list(work.glob("*/*/receipt.json"))) == 15
    assert complete["packages"]["review"]["members"] == 33
    for arm in CFG["arms"]:
        assert read(work / arm / "natural/result.json") == dict(net=arm, quartet=False)
        assert read(work / arm / "quartet/result.json") == dict(net=arm, quartet=True)
    cli.execute(work, "run")
    assert complete == read(work / "complete.json")
