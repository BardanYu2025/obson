import json
import os
from types import SimpleNamespace

import numpy as np
import torch

from src import evaluate
from src.cli import interruption
from src.common import sha
from src.model import Questions
from .synthetic import Stub


def test_evaluation_exports_age_bands_and_charts(monkeypatch, tmp_path):
    market = Stub.m
    monkeypatch.setattr(market, "receipt", "synthetic", raising=False)
    monkeypatch.setattr(market, "panel", lambda *args: [(1, 0)], raising=False)
    rows = [[i, 0] for i in range(8)]
    donors = [[i + 8, 0] for i in range(8)]
    actual = np.stack([market.get(a, 512)["value"][:, :4] for a in rows])
    cfg = tmp_path / "configs"
    cfg.mkdir()
    (cfg / "panels.json").write_text(
        json.dumps(
            {
                "catalog": market.receipt,
                "development": {
                    "1": dict(
                        addresses=rows, donors=donors, blocks=[0] * 8, inside=[True] * 8
                    )
                },
            }
        )
    )
    monkeypatch.setattr(evaluate, "ROOT", tmp_path)

    def fake(net, market, rows, anchor, device, return_states=False):
        if return_states:
            return actual.copy(), np.ones((8, 32, 256), "f2")
        return actual.copy()

    monkeypatch.setattr(evaluate, "reconstruct", fake)
    stub = SimpleNamespace(
        eval=lambda: None, questions=Questions(), direct=lambda z: z[:, -4:, :23]
    )
    out = evaluate.evaluate(market, stub, torch.device("cpu"), tmp_path / "metrics")
    assert out["1"]["bands"]["65-256"]["status"] == "insufficient_support"
    assert out["1"]["whole_window_paired"]["raw_fp64"]["price_mae_bp"] == 0
    assert (tmp_path / "metrics/gallery-1.svg").is_file()
    assert (tmp_path / "metrics/prices-1.npz").is_file()


def test_interruption_saves_verified_only(tmp_path):
    for name in ["dense-42", "moe-42"]:
        folder = tmp_path / name
        folder.mkdir()
        step = folder / "step-256.pt"
        step.write_bytes(b"first")
        (folder / "latest.json").write_text(
            json.dumps(dict(step=256, file=step.name, sha256=sha(step)))
        )
        if name.startswith("moe"):
            step.write_bytes(b"broken")
    interruption(tmp_path, RuntimeError("synthetic"))
    record = next((tmp_path / "download").glob("interrupted-*/reason.json"))
    items = json.loads(record.read_text())["checkpoints"]
    assert len(items) == 1 and items[0]["name"] == "dense-42"
    os.unlink(tmp_path / "dense-42/step-256.pt")
    assert (record.parent / items[0]["file"]).read_bytes() == b"first"
