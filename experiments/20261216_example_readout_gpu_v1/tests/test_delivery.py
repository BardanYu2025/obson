"""Synthetic-only restore in a separate Python process. No GPU required."""

import subprocess
import sys
from pathlib import Path
import torch
import numpy as np
import pytest
from src import delivery, pack, identity
from src.identity import ROOT, CFG
from src.train import Pair


def test_portable(tmp_path, monkeypatch):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    cpu = torch.device("cpu")
    if (ROOT / "release.json").exists():
        release = identity.release()
    else:
        # A disposable packaging fixture for pre-publication unit tests only.
        files = {
            p.relative_to(ROOT).as_posix(): p
            for name in ("src", "configs")
            for p in (ROOT / name).glob("*")
            if p.is_file()
        }
        fixture = tmp_path / "fixture.json"
        identity.save(
            fixture,
            dict(
                id=ROOT.name,
                schema="babel.experiment.release.v1",
                files={k: identity.sha(p) for k, p in files.items()},
            ),
        )
        files["release.json"] = fixture
        release = identity.sha(fixture)
        monkeypatch.setattr(
            delivery,
            "inventory",
            lambda: {"experiment/" + k: p for k, p in files.items()},
        )
    original = subprocess.run

    def fresh(cmd, **opts):
        assert cmd[3:5] == ["src.cli", "restore"]
        code = """import torch,sys
from pathlib import Path
from src.delivery import restore_core
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
restore_core(Path(sys.argv[1]),torch.device('cpu'))
"""
        return original([sys.executable, "-B", "-c", code, cmd[-1]], **opts)

    monkeypatch.setattr(delivery.subprocess, "run", fresh)
    rng = np.random.default_rng(51)
    c = 20000 + rng.integers(-10, 11, (96, 513)).cumsum(1)
    q = np.stack([c, c + 5, c - 3, c], 2).astype(float)
    t = np.arange(96) * 513
    table = np.arange(96 * CFG["updates"]).reshape(-1, 96)
    delivery.save_table(tmp_path, table)
    plan = dict(
        exposure={"schedule": delivery.digest(table)},
        coefficients={"42": 0.1},
        trial=True,
        protocol=CFG,
        source=dict(release=release),
    )
    token = delivery.bind(tmp_path, plan)
    identity.save(tmp_path / "plan-receipt.json", token)
    pair = Pair(42, cpu, 0.1)
    nxt = (q, t, t + 512)
    pair.advance(delivery.now_batch([torch.tensor(v) for v in nxt], 0, cpu))
    pair.checkpoint(tmp_path / "seed-42", token["sha256"], table)
    receipt = delivery.publish(tmp_path, pair, q[:4], nxt)
    assert pair.step == 2
    path = tmp_path / "download" / receipt["name"]
    with path.open("ab") as f:
        f.write(b"fail closed")
    with pytest.raises(ValueError):
        pack.unpack(path, receipt, tmp_path / "other")
    assert Path(str(path) + ".json").exists()


def test_script():
    for f in (ROOT / "scripts").glob("*.sh"):
        subprocess.run(["bash", "-n", str(f)], check=True)
