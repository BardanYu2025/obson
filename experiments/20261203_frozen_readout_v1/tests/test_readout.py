import io
import tarfile

import numpy as np
import pytest
import torch

from src.bank import source_path
from src.common import digest
from src.model import StateModel
from src.path_loss import path_loss
from src.readout import PathReadout, price_paths, reconstruction_loss
from src.scoring import assess, metrics, verdict
from src.train import DESIGN, evaluate, fit, tensor_hash
from src.views import blank_stats

torch.set_num_threads(1)


def fixture(arm):
    torch.manual_seed(37)
    parent = (
        StateModel(
            arm, blank_stats(), width=192, heads=4, ffn=128, layers=1, film_width=32
        )
        .requires_grad_(False)
        .eval()
    )
    n = 8
    z = torch.randn(n, 192)
    facts = torch.zeros(n, 32, 5)
    facts[:, :4, :2] = torch.randn(n, 4, 2) * 0.025
    facts[:, :4, 4] = 1
    facts[1, 2, 4] = 0
    if arm == "P3":
        z[:, :160] = facts.flatten(1)
    wall = torch.arange(-64, 0).repeat(n, 1)
    wall[:, :15] -= 60
    query = torch.randn(n, 64, 10)
    c = torch.tensor(
        [100.0, 101.0, 100.0, 100.0, 99.0, 100.0, 101.0, 99.0], dtype=torch.float64
    ).repeat(8)
    truth = torch.stack((c, c + 1, c - 1, c), -1).repeat(n, 1, 1)
    return parent, {
        "state": z,
        "query": query,
        "wall": wall,
        "truth": truth,
        "anchor": torch.full((n,), 100.0, dtype=torch.float64),
        "week": torch.arange(n),
        "tick": torch.ones(n, dtype=torch.float64),
    }


@pytest.mark.parametrize("arm", ["P2", "P3"])
def test_source_route_and_dense_objective(arm):
    from types import SimpleNamespace
    from src.path_loss import log_ohlc

    parent, b = fixture(arm)
    z = b["state"][:1]
    q = b["query"][:1]
    wall = b["wall"][:1]
    post, pre = price_paths(parent, parent.history, z, q, wall)
    p = np.zeros(64, int)
    g = np.repeat([3, 2, 1, 0], 16)
    phase = np.tile(np.arange(16), 4)
    old, initial, _ = parent.read(
        z, q[0].numpy(), p, p.astype(bool), g, phase, np.arange(64)
    )
    torch.testing.assert_close(post[0], log_ohlc(old), rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(pre[0], log_ohlc(initial), rtol=1e-6, atol=1e-7)
    s = SimpleNamespace(
        physical=b["truth"][0].numpy(), anchor=100.0, geom=np.zeros((64, 5))
    )
    s.geom[:, 3] = wall[0].numpy()
    scales = torch.ones(6, dtype=torch.float64)
    a = path_loss(old, s, np.arange(64), scales)
    v = reconstruction_loss(post, b["truth"][:1], b["anchor"][:1], wall, scales)
    torch.testing.assert_close(a, v, rtol=1e-6, atol=1e-7)


def test_only_joint_uses_other_addresses_and_never_crosses_recess():
    p, b = fixture("P2")
    z = b["state"][:1]
    q = b["query"][:1]
    w = b["wall"][:1]
    alt = q.clone()
    alt[:, 30] += 8
    for mode in ["point", "joint"]:
        h = PathReadout(192, 32, mode)
        first = h(z, q, w)
        second = h(z, alt, w)
        assert torch.equal(first[:, :15], second[:, :15])
        assert bool((first[:, 25] != second[:, 25]).any()) == (mode == "joint")


def test_known_turns_false_positives_and_stops():
    _, bank = fixture("P2")
    truth = bank["truth"].numpy()
    args = [
        truth,
        bank["wall"].numpy(),
        bank["anchor"].numpy(),
        bank["tick"].numpy(),
        bank["week"].numpy(),
        DESIGN,
    ]
    exact = metrics(truth, *args)
    assert exact["turn_recall"] == exact["precision"] == 1
    assert exact["flat_false"] == exact["false_per_true"] == 0
    assert exact["turns"] == exact["hits"] and exact["direction"] == 1
    ref = {
        **exact,
        "turn_recall": 0.9,
        "weeks": {w: [n, h - 1] for w, (n, h) in exact["weeks"].items()},
    }
    d = {**DESIGN, "min_turns_per_week": 1}
    score = assess({"joint": exact, "point": ref, "source": ref}, d)
    assert score["effective"] and score["absolute_pass"]
    assert verdict({k: score for k in d["sources"]}, d)[
        "eligible_for_independent_confirmation"
    ]
    same = assess({k: exact for k in ("point", "source", "joint")}, d)
    assert not same["effective"]
    failed = assess(
        {"joint": {**exact, "false_per_true": 0.11}, "point": ref, "source": ref}, d
    )
    assert not failed["effective"]
    sparse = assess(
        {"joint": exact, "point": ref, "source": ref}, {**d, "min_weeks": 9}
    )
    assert (
        verdict({k: sparse for k in d["sources"]}, d)["decision"]
        == "insufficient_support"
    )
    with pytest.raises(ValueError):
        verdict({}, d)


@pytest.mark.parametrize("arm", ["P2", "P3"])
def test_fit_freeze_and_resume_same_update(tmp_path, arm, monkeypatch):
    from src import train

    parent, bank = fixture(arm)
    d = {
        **DESIGN,
        "fit_windows": 8,
        "batch": 4,
        "steps": 4,
        "warmup": 1,
        "save_every": 2,
        "head_width": 32,
    }
    fingerprint = tensor_hash(parent.state_dict())
    for mode in DESIGN["head_types"]:
        expected, init = fit(
            parent, mode, bank, tmp_path / (mode + "-uninterrupted"), "pair", d, "cpu"
        )
        original = train.save_checkpoint

        def interrupt(*args, **kwargs):
            original(*args, **kwargs)
            raise InterruptedError()

        with monkeypatch.context() as patch:
            patch.setattr(train, "save_checkpoint", interrupt)
            with pytest.raises(InterruptedError):
                fit(parent, mode, bank, tmp_path / mode, "pair", d, "cpu")
        resumed, again = fit(parent, mode, bank, tmp_path / mode, "pair", d, "cpu")
        assert init == again and tensor_hash(resumed.state_dict()) == tensor_hash(
            expected.state_dict()
        )
        assert tensor_hash(parent.state_dict()) == fingerprint and all(
            p.grad is None for p in parent.parameters()
        )
        results = evaluate(parent, {mode: resumed}, bank, "cpu", d)
        assert results[mode]["post"]["turns"] == results["source"]["post"]["turns"]


def test_pinned_archive_and_corrupt_live_fallback(tmp_path):
    import hashlib

    content = b"test checkpoint"
    rel = "weights/test.pt"
    path = tmp_path / "example.tar.gz"
    with tarfile.open(path, "w:gz") as t:
        m = tarfile.TarInfo("run/" + rel)
        m.size = len(content)
        t.addfile(m, io.BytesIO(content))
    live = tmp_path / "runs/path64-P2-42" / rel
    live.parent.mkdir(parents=True)
    live.write_bytes(b"incomplete")
    pin = {
        "checkpoint": {"path": rel, "sha256": hashlib.sha256(content).hexdigest()},
        "package": path.name,
        "package_sha256": digest(path),
    }
    result = source_path("P2-42", pin, tmp_path, tmp_path, tmp_path / "cache")
    assert result.read_bytes() == content
    assert live.read_bytes() == b"incomplete"


def test_synthetic_pair_export_clean_restore_and_replay(tmp_path, monkeypatch):
    """Use synthetic states only, exercise the production paired fit/export/replay orchestration."""
    import json
    from src import assets, bank as bank_module, model as model_module, train
    from src.common import json_file

    parent, b = fixture("P3")
    checkpoint = tmp_path / "synthetic-parent.pt"
    torch.save(
        {"model": parent.state_dict(), "run": "fixture", "step": 5000}, checkpoint
    )
    pin = {"checkpoint": {"sha256": digest(checkpoint)}, "run": "fixture"}
    d = {
        **DESIGN,
        "fit_windows": 8,
        "decision_windows": 8,
        "batch": 4,
        "steps": 2,
        "warmup": 1,
        "save_every": 1,
        "head_width": 32,
        "min_turns_per_week": 1,
    }
    monkeypatch.setattr(train, "DESIGN", d)
    monkeypatch.setattr(train, "PINS", {"P3-42": pin})

    def factory(arm, stats):
        return StateModel(
            arm, stats, width=192, heads=4, ffn=128, layers=1, film_width=32
        )

    monkeypatch.setattr(model_module, "StateModel", factory)
    monkeypatch.setattr(bank_module, "StateModel", factory)
    monkeypatch.setattr(train, "source_probe", lambda *a: None)
    monkeypatch.setattr(
        bank_module, "encode_chunk", lambda *a: {k: v.numpy() for k, v in b.items()}
    )
    monkeypatch.setattr(train, "banks", lambda *a: {"fit": b, "decision": b})
    isolated = tmp_path / "synthetic-source"
    json_file(isolated / "release.json", {"files": {}})
    monkeypatch.setattr(assets, "ROOT", isolated)
    release = {
        "release_sha256": digest(isolated / "release.json"),
        "commit": "synthetic",
    }
    monkeypatch.setattr(train, "release_id", lambda published=False: release)
    download = tmp_path / "download"
    download.mkdir()
    args = (
        "P3-42",
        checkpoint,
        None,
        blank_stats(),
        tmp_path / "new",
        download,
        release,
        "cpu",
    )
    proof = train.run_pair(*args, preflight_only=True)
    first = train.run_pair(*args, checked=proof)
    assert first == train.run_pair(*args, checked=proof)
    (package,) = download.glob("*.tar.gz")
    restored = tmp_path / "restored"
    assets.restore_package(package, restored)
    assert train.replay(restored / "run", "cpu") == first
    receipt = json.loads((restored / "run/freeze.json").read_text())
    assert (
        receipt["identical_description"]
        and receipt["params_per_head"]["point"] == receipt["params_per_head"]["joint"]
    )
    assert receipt["paired_exposure"]["examples"] == 8
