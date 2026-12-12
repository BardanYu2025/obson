import json
import shutil
import subprocess
import sys
import tarfile

import pytest
import torch

from src import cli, package
from src.common import ROOT, save_json, sha
from src.prices import batch
from src.runtime import update, write_checkpoint
from test_autoencoder import fixture, tiny


@pytest.mark.parametrize("arm", ["local"])
def test_archive_clean_child_replays_one_synthetic_update(tmp_path, monkeypatch, arm):
    # Stage a standalone copy with a temporary seal. The child imports only this copy.
    code = tmp_path / "code"
    shutil.copytree(
        ROOT / "src", code / "src", ignore=shutil.ignore_patterns("__pycache__")
    )
    shutil.copytree(ROOT / "configs", code / "configs")
    shutil.copyfile(ROOT / "experiment.json", code / "experiment.json")
    members = {
        f.relative_to(code).as_posix(): sha(f) for f in code.rglob("*") if f.is_file()
    }
    save_json(code / "release.json", {"files": members})
    monkeypatch.setattr(package, "ROOT", code)
    weights = [0.6, 0.15, 0.1, 0.15]
    model = tiny(arm, weights)
    m = fixture()
    opt = torch.optim.AdamW(model.parameters())
    device = torch.device("cpu")
    update(model, opt, m, 1, 1, device, addresses=[(0, 0), (0, 100)])
    folder = tmp_path / "work" / "seed-42"
    folder.mkdir(parents=True)
    save_json(folder.parent / "plan.json", {"training_steps": 1})
    save_json(folder.parent / "wall-clock.json", {"synthetic": True})
    save_json(folder.parent / "fit-control.json", {"synthetic": True})
    save_json(folder.parent / "loss-balance.json", {"weights": weights})
    save_json(folder.parent / "initialization-plan.json", {"synthetic": True})
    record = {
        "owner": {"release": sha(code / "release.json")},
        "parent": {"test": "original"},
        "wall_deadline": None,
    }
    save_json(folder.parent / "continuation.json", record)
    ident = {
        "continuation_sha256": sha(folder.parent / "continuation.json"),
        "parent": record["parent"],
        "release": sha(code / "release.json"),
        "training_steps": 1,
        "plan_sha256": sha(folder.parent / "plan.json"),
        "arm": arm,
        "loss_weights": weights,
        "loss_balance_sha256": sha(folder.parent / "loss-balance.json"),
    }
    write_checkpoint(folder, model, opt, ident, 42, 1, 1, "synthetic")
    x = batch(m, [(0, 0)], False, device)["x"]
    anchor = torch.tensor([m.get((0, 0), 512)["value"][0, 0]])
    state, pred = package.witness(model, x, anchor)
    torch.save(
        {
            "input": x,
            "anchor": anchor,
            "z": state,
            "price": pred,
            "auxiliary": package.auxiliary_witness(model, x),
        },
        folder / "witness.pt",
    )
    work = folder.parent
    save_json(work / "preflight.json", {"device": "synthetic CPU fixture"})
    save_json(work / "qualification.json", {"market": "synthetic"})
    save_json(folder / "development/metrics.json", {"synthetic": True})
    child_run = subprocess.run
    probe = """import sys,torch
from src import package,runtime,cli
from src.model import Learner
from src.common import DESIGN
cfg={**DESIGN,'width':24,'layers':2,'heads':3,'ff_width':48,'state':32,'decoder_width':24,'decoder_layers':2,'decoder_heads':3,'decoder_ff':48,'address_channels':4,'similarity_width':8}
torch.set_num_threads(2)
runtime.device_setup=lambda:torch.device('cpu')
package.Learner=lambda **kw:Learner(cfg,**kw)
DESIGN['step_tiers']=[1]
cli.execute(type("Restore", (), {"action": "restore", "package": sys.argv[1]})())
"""

    def isolated(cmd, **kwargs):
        assert "PYTHONPATH" not in kwargs["env"]
        return child_run([sys.executable, "-c", probe, cmd[-1]], **kwargs)

    monkeypatch.setattr(package.subprocess, "run", isolated)
    dest = work / "download"
    package.export(folder, dest, work / "preflight.json")
    before = (dest / "seed-42.tar.gz.json").read_bytes()
    package.export(folder, dest, work / "preflight.json")
    assert (dest / "seed-42.tar.gz.json").read_bytes() == before
    with tarfile.open(dest / "seed-42.tar.gz") as archive:
        assert (
            "checkpoint.pt" in archive.getnames() and "witness.pt" in archive.getnames()
        )
        manifest = json.load(archive.extractfile("members.json"))
        assert (
            "loss-balance.json" in manifest and "initialization-plan.json" in manifest
        )
        assert (
            manifest["checkpoint.pt"]["bytes"] == (folder / "step-1.pt").stat().st_size
        )
    save_json(dest / "development-decision.json", {"synthetic": True})
    package.review_package(work, "development", dest / "development-decision.json")
    checksum = sha(dest / "development-review.tar.gz")
    package.review_package(work, "development", dest / "development-decision.json")
    assert sha(dest / "development-review.tar.gz") == checksum
    save_json(folder / "development/metrics.json", {"synthetic": False})
    with pytest.raises(ValueError, match="changed"):
        package.review_package(work, "development", dest / "development-decision.json")
    monkeypatch.setattr(cli, "ROOT", code)
    cli.save_interrupted(work, "run", RuntimeError("fixture"))
    snap = next(dest.glob("interrupted-*/interruption.json"))
    copy = json.loads(snap.read_text())["checkpoints"]["seed-42"]["snapshot_file"]
    assert (snap.parent / copy).samefile(folder / "step-1.pt")
