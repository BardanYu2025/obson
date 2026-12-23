import subprocess
import sys
import os
from types import SimpleNamespace
import numpy as np
import torch
import pytest
from src.train import initialize, update, fingerprint
from src.storage import checkpoint, proof, resume, package
from src.identity import save, check, stamp, ROOT
from src.preflight import approved
from src.cli import points


def test_resume_and_new_process(tmp_path, monkeypatch):
    # Real storage and optimizer, artificial quotes only.
    dev = torch.device("cpu")
    torch.set_num_threads(1)
    gen = np.random.default_rng(21)
    tape = gen.integers(121456, 123456, (1024, 5))
    data = SimpleNamespace(
        scale=np.ones((3, 6, 2)), tape=tape, full={("train", 1): [0, 1]}
    )
    data.arrays = lambda r: (tape[:, 1:].reshape(2, 512, 4) / 1e4, None)
    rows = np.array([[0, 512, 1], [4, 32, 2]])
    net, opt = initialize(873, dev)
    rec = update(net, opt, data, rows, 1024, 1)
    file = checkpoint(tmp_path, net, opt, 873, "code", 1, [rec])

    def fresh(a, b):
        s = "import torch,sys;from pathlib import Path;from src.replay import replay;torch.set_num_threads(1);replay(Path(sys.argv[1]),Path(sys.argv[2]),torch.device('cpu'))"
        subprocess.run(
            [sys.executable, "-B", "-c", s, str(a), str(b)],
            check=True,
            env=dict(os.environ, PYTHONPATH=str(ROOT)),
        )

    monkeypatch.setattr("src.storage.fresh", fresh)
    proof(net, opt, file, data, dev, 873, 1024, rows)
    after = fingerprint(net)
    net, opt = initialize(873, dev)
    with pytest.raises(ValueError):
        resume(tmp_path, net, opt, 873, "wrong")
    step, h = resume(tmp_path, net, opt, 873, "code")
    assert step == 1 and h == [rec]
    update(net, opt, data, rows, 1024, 2)
    assert fingerprint(net) == after


def test_delivery(tmp_path):
    p = tmp_path / "plan.json"
    save(p, dict(ident="gpu", orders="a", steps=17661, seeds=[873, 874], budget=4096))
    save(tmp_path / "plan-receipt.json", stamp(p))
    assert approved(tmp_path, "gpu", "a")["budget"] == 4096
    assert max(points()) == 17661 and len(points()) == 11
    with pytest.raises(AssertionError):
        approved(tmp_path, "gpu", "b")
    f = tmp_path / "sample.tar.gz"
    check(f, package(f, {"x/plan.json": p}))
    save(p, {})
    with pytest.raises(ValueError):
        approved(tmp_path, "gpu", "a")
