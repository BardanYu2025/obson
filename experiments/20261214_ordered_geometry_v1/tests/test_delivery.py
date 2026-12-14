"""Synthetic standalone replay of a one-step fixture. No real weights or market access."""

import json
import shutil
import subprocess
import sys

import torch
from src import package
from src.common import ROOT, save_json, sha
from src.train import create, snapshot

from .synthetic import Stub


def test_empty_directory_cpu_replay(tmp_path, monkeypatch):
    device = torch.device("cpu")
    torch.set_num_threads(2)
    fixture = tmp_path / "fixture"
    for item in ["src", "configs"]:
        shutil.copytree(
            ROOT / item, fixture / item, ignore=shutil.ignore_patterns("__pycache__")
        )
    design = fixture / "configs/design.json"
    save_json(design, dict(json.loads(design.read_text()), updates=1))
    members = {
        str(path.relative_to(fixture)): sha(path)
        for path in fixture.rglob("*")
        if path.is_file()
    }
    save_json(
        fixture / "release.json",
        dict(files=members, id=ROOT.name, schema="babel.experiment.release.v1"),
    )
    monkeypatch.setattr(package, "ROOT", fixture)
    worker = tmp_path / "order-42"
    (worker / "dev").mkdir(parents=True)
    save_json(
        tmp_path / "plan.json",
        dict(identity=dict(release=sha(fixture / "release.json"))),
    )
    save_json(tmp_path / "plan-receipt.json", dict(sha256=sha(tmp_path / "plan.json")))
    save_json(tmp_path / "source.json", dict(fixture=True))
    save_json(worker / "diagnostics.json", {})
    save_json(worker / "steps.jsonl", dict(step=1))
    net, opt = create("order", 42, device)
    sum(p.square().mean() for p in net.parameters()).backward()
    opt.step()
    ident = dict(arm="order", seed=42, plan=sha(tmp_path / "plan.json"))
    snapshot(worker, net, opt, ident, 1, "synthetic")
    launch = subprocess.run

    def restore_cpu(command, **kw):
        assert command[2:6] == ["-m", "src.cli", "restore", "--directory"]
        assert "PYTHONPATH" not in kw["env"] and kw["cwd"] != ROOT
        cmd = "import torch,sys,pathlib;from src.package import restore;torch.set_num_threads(2);restore(pathlib.Path(sys.argv[1]),torch.device('cpu'))"
        return launch([sys.executable, "-B", "-c", cmd, command[-1]], **kw)

    monkeypatch.setattr(package.subprocess, "run", restore_cpu)
    rec = package.export(worker, net.eval(), Stub(), device)
    assert rec["clean_restore"] and rec["step"] == 1
    assert rec["sha256"] == sha(tmp_path / "download/order-42.tar.gz")
