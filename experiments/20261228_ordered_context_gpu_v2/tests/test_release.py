"""Artificial prices and random weights only. No server evidence or real data."""

from pathlib import Path
import json
import numpy as np
import torch
import pytest
from src import cli, train
from src.identity import CFG, stamp, read, check, save
from src.writer import Axis, write_record, standardize, recover_record
from src.prices import encode, round_trip
from src.inference import decode
from src.model import Model
from src.delivery import package


def test_4096_typed_price_round_trip():
    torch.manual_seed(981)
    torch.set_num_threads(2)
    net = Model().eval().requires_grad_(False)
    bars = np.random.default_rng(22).normal(size=(2, 512, 4)) * 0.2 + 1000
    bars[:, :, 1] = bars.max(-1) + 1
    bars[:, :, 2] = bars.min(-1) - 1
    z = encode(net, bars)
    assert z.shape == (2, 4096)
    # Exercise the full 4093-dimensional QR and FP32 crossing on generated inputs.
    layer = Axis(4093, 22)
    with torch.no_grad():
        m = (*standardize(torch.from_numpy(z[:, 3:])), layer.matrices())
        p, err, saved = round_trip(net, z, m)
        assert p.shape == bars.shape and err < 1e-5
        assert saved.nbytes == 32768
        for n in (1, 7, 64):
            short = encode(net, bars[:, -n:])
            restored = recover_record(write_record(torch.from_numpy(short), m), m)
            assert decode(net, restored.numpy()).shape == (2, n, 4)


def test_partial_recovery(monkeypatch, tmp_path):
    monkeypatch.setitem(CFG, "epochs", 6)
    monkeypatch.setitem(CFG, "every", 2)
    x = torch.randn(256, 32)
    y = torch.randn(256, 150, dtype=torch.double)
    y -= y.mean(0)
    actual = train.train_step

    def stop(*args):
        if args[4] == 4:
            raise KeyboardInterrupt
        return actual(*args)

    monkeypatch.setattr(train, "train_step", stop)
    with pytest.raises(KeyboardInterrupt):
        train.fit(tmp_path / "cut", "x", x, y, 873, "shuffled")
    assert read(tmp_path / "cut/latest.json")["epoch"] == 2
    monkeypatch.setattr(train, "train_step", actual)
    a = train.fit(tmp_path / "cut", "x", x, y, 873, "shuffled")
    b = train.fit(tmp_path / "full", "x", x, y, 873, "shuffled")
    for k in ("weights", "adam"):
        assert a["latest"][k] == b["latest"][k]


def test_separate_plan_and_repeated_execution(tmp_path, monkeypatch):
    root = tmp_path / "code"
    root.mkdir()
    (root / "publication.json").write_text("{}")
    monkeypatch.setattr(cli, "ROOT", root)
    work = tmp_path / "out"
    work.mkdir()
    calls = []
    monkeypatch.setattr(cli, "setup", lambda: ("cpu", dict(fake="yes")))
    monkeypatch.setattr(cli, "inputs", lambda: None)
    monkeypatch.setattr(cli, "offline_ticks", lambda: {})
    monkeypatch.setattr(cli, "require_disk", lambda *_: None)
    monkeypatch.setattr(cli, "support", lambda *_: {})
    save(root / "configs/windows.json", dict(coverage={}, addresses={}))
    save(root / "configs/read_panels.json", {})
    monkeypatch.setattr(cli, "reader_panels", lambda _: ({}, {}))
    monkeypatch.setattr(
        cli, "contents", lambda *_: {f"scores/native-{k}.npz": b"" for k in (1, 5, 15)}
    )

    class Fake:
        spec = {}
        price = None

        def get(self, k):
            return self

    monkeypatch.setattr(cli, "Panel", lambda *_: Fake())
    rec = {"trained": "w", "initial": "init"}
    monkeypatch.setattr(cli, "restore", lambda *_: (None, None, rec))
    monkeypatch.setattr(cli, "unchanged", lambda *_: None)

    def pilot(work, arm, *args):
        calls.append(("pilot", arm))
        return dict(witness=rec, update_sec=30, other_sec=2, peak_gib=1)

    def formal(work, arm, *args):
        calls.append(("run", arm))
        data = dict(mechanism=True, complex=False, beyond_raw=False)
        return dict(
            plan=cli.sha(work / "plan.json"), verdict=dict(held=data, seen=data)
        )

    monkeypatch.setattr(cli, "pilot", pilot)
    monkeypatch.setattr(cli, "formal", formal)

    def export(work, arm, result):
        tic = package(
            work / "download" / f"{arm}.tar.gz", {"plan.json": work / "plan.json"}
        )
        cli.certified(
            work / "formal" / arm / "export.json", dict(receipt=tic, result=result)
        )

    monkeypatch.setattr(cli, "archive_run", export)
    with pytest.raises(FileNotFoundError):
        cli.execute(work, "run")
    cli.execute(work, "preflight")
    assert calls == [("pilot", a) for a in CFG["arms"]]
    cli.execute(work, "run")
    cli.execute(work, "run")
    assert calls[2:] == [("run", a) for a in CFG["arms"]]
    meta = cli.verified(work / "complete.json")
    assert meta["summary"]["mechanism"] and not meta["summary"]["complex"]
    assert not meta["summary"]["holdout_open"]
    f = work / "download" / meta["review"]["name"]
    check(f, meta["review"])
    f.write_bytes(b"tamper")
    with pytest.raises(ValueError):
        cli.execute(work, "run")


def test_checkpoint_metadata_and_inputs_are_immutable(tmp_path):
    f = tmp_path / "x.json"
    save(f, dict(info=4))
    meta = stamp(f)
    Path(f).write_text(json.dumps({"info": 1}))
    with pytest.raises(ValueError):
        check(f, meta)


def test_full_export_and_empty_restore(tmp_path):
    from src.delivery import unpack

    p = tmp_path / "checkpoint"
    p.write_bytes(b"x" * 123)
    receipt = package(tmp_path / "archive.tar.gz", {"model/step.pt": p})
    dest = tmp_path / "test"
    dest.mkdir()
    unpack(tmp_path / "archive.tar.gz", receipt, dest)
    assert (dest / "model/step.pt").read_bytes() == p.read_bytes()
    with pytest.raises(ValueError):
        unpack(tmp_path / "archive.tar.gz", receipt, dest)
