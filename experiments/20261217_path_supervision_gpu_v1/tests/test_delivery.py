"""Exercise actual preflight, checkpoints, scoring and clean, standalone imports on synthetic data."""

import shutil
import subprocess
import sys
import numpy as np
import torch
import pytest
from src import cli, delivery, identity
from src.data import DT, digest
from src.identity import CFG, save, read, sha
from src.panel import TASKS
from src.evaluate import fixed_local


def test_two_seeds_and_clean_replay(tmp_path, monkeypatch):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    for k, v in dict(
        base_steps=2,
        branch_steps=3,
        batch=4,
        preflight_base=2,
        preflight_steps=3,
        calibration_batches=1,
        checkpoint=1,
        support=2,
        eval_batch=8,
        draws=40,
    ).items():
        monkeypatch.setitem(CFG, k, v)
    root = tmp_path / "fixture"
    for directory in ("src", "configs"):
        shutil.copytree(
            identity.ROOT / directory,
            root / directory,
            ignore=shutil.ignore_patterns("__pycache__"),
        )
    save(root / "configs/protocol.json", CFG)
    files = {
        str(path.relative_to(root)): sha(path)
        for path in root.rglob("*")
        if path.is_file()
    }
    save(
        root / "release.json",
        dict(
            schema="babel.experiment.release.v1",
            id="20261217_path_supervision_gpu_v1",
            files=files,
        ),
    )
    for mod in (identity, delivery):
        monkeypatch.setattr(mod, "ROOT", root)
    run = subprocess.run

    def invoke(cmd, **kw):
        assert cmd[2:5] == ["-m", "src.cli", "restore"]
        # Replace only the CUDA device check in the clean child.
        bootstrap = """import torch,sys
from src import cli
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
cli.device_setup=lambda:torch.device('cpu')
sys.argv=['src.cli','restore',sys.argv[1]]
cli.main()
"""
        return run([sys.executable, "-B", "-c", bootstrap, cmd[-1]], **kw)

    monkeypatch.setattr(delivery.subprocess, "run", invoke)
    bars = np.zeros(527 * 32, dtype=DT)
    rng = np.random.default_rng(453)
    bars["m"] = np.arange(len(bars))
    c = 10000 + rng.normal(size=len(bars)).cumsum()
    o = c + rng.normal(size=len(bars))
    bars["x"][:, :4] = np.round(
        np.stack([o, np.maximum(o, c) + 0.2, np.minimum(o, c) - 0.1, c], 1), 4
    )
    starts = np.arange(32) * 527
    panels = dict(
        schedule=starts[:20].reshape(5, 4),
        cal_start=starts[20:26] + 15,
        dev_start=starts[26:] + 15,
    )
    for split in ("dev", "cal"):
        for k in TASKS:
            panels[split + "_" + k] = np.array([[0, 0, 1, 2, 0], [1, 3, 4, 5, 1]])
    # Ensure the first high is before the first low on query and candidate 1.
    for i, j in enumerate(starts[26:29]):
        k = j + 31
        bars["x"][k + (13 if i == 2 else 2), 1] = 12000
        bars["x"][k + (2 if i == 2 else 13), 2] = 8000
    panels["order"] = np.array([[1, 0, 1, 2, 31, 31, 31, 0]])
    fixed_local(panels, bars)
    work = tmp_path / "work"
    work.mkdir()
    base = dict(
        protocol=CFG,
        source=dict(release=identity.release()),
        exposure={k: dict(sha256=digest(x)) for k, x in panels.items()},
    )
    device = torch.device("cpu")
    pilots = {
        str(s): cli.disposable(work, device, bars, panels, base, s)
        for s in CFG["seeds"]
    }
    assert not list(work.glob("seed-*"))
    token = delivery.bind(work, dict(**base, pilots=pilots, trial=False), panels)
    plan, actual = delivery.verify(work, False)
    assert actual == token
    cli.run_all(work, device, bars, panels, plan, token)
    done = read(work / "complete.json")
    assert len(done["archives"]) == 2 and done["decision"]["final_holdout"] is False
    for stamp in [*done["archives"].values(), done["review"]]:
        delivery.check_receipt(work, stamp)
    # If export was interrupted after delivering both seeds it must not train again.
    (work / "complete.json").unlink()
    cli.run_all(work, device, bars, panels, plan, token)
    assert read(work / "complete.json")["decision"] == done["decision"]
    with (work / "panels.npz").open("ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError):
        delivery.verify(work, False)
