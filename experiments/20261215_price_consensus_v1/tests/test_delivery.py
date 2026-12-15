"""Temporary, randomly initialized weights and invented prices only."""

import sys
import tarfile
import subprocess
import shutil
from pathlib import Path
import torch
import numpy as np
import pytest
from src import assets, identity, fit, archive, cli
from src.frozen import FrozenEncoder, FrozenPrice, load_frozen
from src.identity import SOURCE, CFG, save, sha
from .toy import data


def test_archive_and_corruption(tmp_path, monkeypatch):
    names = {}
    for s in ("rank-42", "event-42", "rank-43", "event-43"):
        file = tmp_path / (s + ".tar.gz")
        file.write_bytes(s.encode())
        receipt = Path(str(file) + ".json")
        save(receipt, dict(clean_restore=True))
        names[s] = dict(
            name=file.name,
            sha256=sha(file),
            bytes=file.stat().st_size,
            receipt_sha256=sha(receipt),
        )
    monkeypatch.setitem(SOURCE["archive"], "weights", names)
    backup = tmp_path / "retained.tar"
    assets.preserve(tmp_path, backup)
    before = sha(backup)
    assets.preserve(tmp_path, backup)
    assert sha(backup) == before
    file.write_bytes(b"lost")
    with pytest.raises(ValueError):
        assets.preserve(tmp_path, backup)
    assets.verify_backup(backup)
    with tarfile.open(backup) as stream:
        offset = stream.getmembers()[0].offset_data
    with backup.open("r+b") as f:
        f.seek(offset)
        f.write(b"X")
    with pytest.raises(ValueError):
        assets.verify_backup(backup)


def test_two_steps_interrupt_resume_export_and_clean_load(tmp_path, monkeypatch):
    cpu = torch.device("cpu")
    torch.set_num_threads(2)
    torch.manual_seed(778)
    folder = tmp_path / "fake"
    work = tmp_path / "work"
    work.mkdir()
    folder.mkdir()
    code = tmp_path / "code"
    shutil.copytree(
        identity.ROOT / "src",
        code / "src",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    monkeypatch.setattr(identity, "ROOT", code)
    monkeypatch.setattr(archive, "ROOT", code)
    for k, v in dict(steps=2, warmup=1, checkpoint=1, batch=2, periods=[1]).items():
        monkeypatch.setitem(CFG, k, v)
    torch.save(
        dict(arm="event", state=FrozenEncoder().state_dict()), folder / "encoder.pt"
    )
    torch.save(FrozenPrice().state_dict(), folder / "price.pt")
    for name in ("encoder.pt", "price.pt"):
        stamp = {"sha256": sha(folder / name), "bytes": (folder / name).stat().st_size}
        monkeypatch.setitem(
            SOURCE["parents"]["event-42"]["members"], "run/" + name, stamp
        )
    save(code / "configs/parents.json", SOURCE)
    save(code / "configs/protocol.json", CFG)
    files = {str(f.relative_to(code)): sha(f) for f in code.rglob("*") if f.is_file()}
    save(
        code / "release.json",
        dict(
            schema="babel.experiment.release.v1",
            id="20261215_price_consensus_v1",
            files=files,
        ),
    )
    frozen = load_frozen(folder, cpu)
    heads, _ = fit.create(42, cpu)
    plan = {
        "profiles": {
            "42": dict(
                initial=fit.digest(heads["free"]),
                parent=[fit.digest(h) for h in frozen],
            )
        }
    }
    save(work / "plan.json", plan)
    y = data(torch.Generator().manual_seed(56), 4)[2].double()
    x = torch.exp(y / 1e4).numpy()

    class Synthetic:
        def get(self, addr, split):
            assert split == "train"
            return x[addr[0]]

    with torch.no_grad():
        z = frozen[0](y)
        base = torch.exp(frozen[1](z).double() / 1e4).numpy()

    def fake_panel(*args):
        return dict(
            blocks=np.arange(8),
            truth=x,
            memory=z.numpy(),
            old=base,
            dct=x,
            shuffle=base[::-1],
        )

    monkeypatch.setattr(fit, "development", fake_panel)
    original = subprocess.run
    calls = []

    def replay(cmd, **kwargs):
        assert cmd[4] == "restore"
        calls.append(cmd[-1])
        program = "import torch,sys; from pathlib import Path; from src.archive import check_restore; torch.set_num_threads(2); check_restore(Path(sys.argv[1]),torch.device('cpu'))"
        return original([sys.executable, "-B", "-c", program, cmd[-1]], **kwargs)

    monkeypatch.setattr(archive.subprocess, "run", replay)
    addr = np.arange(8).reshape(2, 2, 2) % 8
    args = (work, 42, plan, Synthetic(), addr, folder, cpu)
    update = cli.update

    def stop(*args, **kwargs):
        if args[4] == 2:
            raise KeyboardInterrupt()
        return update(*args, **kwargs)

    monkeypatch.setattr(cli, "update", stop)
    with pytest.raises(KeyboardInterrupt):
        cli.run(*args)
    assert (work / "seed-42/step-1.pt").exists()
    monkeypatch.setattr(cli, "update", update)
    result = cli.run(*args)
    assert result["1"]["windows"] == 8
    assert cli.run(*args) == result and len(calls) == 1
    (work / "seed-42/reports/history.json").write_bytes(b"broken")
    with pytest.raises(ValueError):
        cli.run(*args)
