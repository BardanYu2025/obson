import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src import matrix, runtime, budget
from src.balance import parameter_digest
from src.common import DESIGN, save_json
from src.loss import loss_terms, per_window
from src.prices import batch
from test_autoencoder import fixture, tiny


def tiny_init(seed, device, arm="local", loss_weights=None):
    torch.manual_seed(seed)
    net = tiny(arm, loss_weights).to(device)
    return net, torch.optim.AdamW(net.parameters())


def test_actual_formal_seed_fingerprints_verified_before_training(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(matrix, "init", tiny_init)
    hashes = matrix.verify_initializations(
        tmp_path, {"release": "test"}, torch.device("cpu"), [0.5, 0.25, 0.25]
    )
    assert hashes["42"] != hashes["43"]
    for seed in DESIGN["seeds"]:
        for arm in DESIGN["arms"]:
            net, _ = tiny_init(seed, "cpu", arm)
            assert hashes[str(seed)] == parameter_digest(net)
    monkeypatch.setattr(runtime, "init", tiny_init)
    with pytest.raises(ValueError, match="paired preflight"):
        runtime.train(
            None,
            tmp_path,
            {"training_steps": 8192, "paired_initializations": {"42": "corrupt"}},
            42,
            1,
            torch.device("cpu"),
            {},
        )
    with pytest.raises(ValueError, match="identity"):
        matrix.verify_initializations(
            tmp_path, {"release": "changed"}, torch.device("cpu"), [0.5, 0.25, 0.25]
        )


def test_period_controls_loss_normalization_only():
    net = tiny()
    b = batch(fixture(), [(0, 0)], False, "cpu")
    b = {k: v.repeat(3, *([1] * (v.ndim - 1))) for k, v in b.items()}
    b["period_index"] = torch.arange(3)
    terms, z = loss_terms(net, b)
    # Change only the normalization metadata; the entire encoder output is bitwise unchanged.
    _, switched_z = loss_terms(net, {**b, "period_index": b["period_index"].flip(0)})
    torch.testing.assert_close(z, switched_z, rtol=0, atol=0)
    pred = net.decode(z)
    rows = [
        per_window(
            pred[i : i + 1],
            b["target"][i : i + 1],
            b["turn_edges"][i : i + 1],
            net.period_loss_scales[i],
            net.period_feature_scales[i],
            b["x"][i : i + 1, :, :4],
        )[0]
        for i in range(3)
    ]
    torch.testing.assert_close(terms, torch.stack(rows).mean(0))
    assert not torch.allclose(rows[0], rows[2])


def test_flat_no_turn_output_finishes_with_failed_comparison(tmp_path):
    true = np.repeat(fixture().bars["value"][None, :512, :4], 8, axis=0)
    flat = np.broadcast_to(true[:, :1, :1], true.shape).copy()

    def save(local):
        for seed in DESIGN["seeds"]:
            for arm, prediction in (("local", local), ("direct", flat)):
                p = tmp_path / arm / f"seed-{seed}/development"
                p.mkdir(parents=True, exist_ok=True)
                np.savez(
                    p / "prices-1.npz",
                    true=true,
                    prediction=prediction,
                    addresses=np.arange(16).reshape(8, 2),
                    time=np.tile(np.arange(512), (8, 1)),
                    market_block=np.arange(8),
                    whole_block=np.ones(8, bool),
                )

    save(true)
    result = matrix.paired_comparison(tmp_path)
    assert result["both_seeds_support"]
    assert result["seeds"]["42"]["metrics"]["direct"]["peak_precision"] is None
    save(flat)
    result = matrix.paired_comparison(tmp_path)
    assert not result["both_seeds_support"]
    assert all(r["status"] == "scored" for r in result["seeds"].values())


def test_failed_fit_gate_cannot_start_any_formal_run(tmp_path, monkeypatch):
    weights = [0.5, 0.25, 0.25]
    for name in (
        "loss-balance.json",
        "plan.json",
        "wall-clock.json",
        "qualification.json",
        "preflight.json",
        "initialization-plan.json",
    ):
        save_json(tmp_path / name, {})
    monkeypatch.setattr(matrix, "calibrate", lambda *args: {"weights": weights})
    monkeypatch.setattr(
        matrix, "verify_initializations", lambda *args: {"42": "a", "43": "b"}
    )
    monkeypatch.setattr(
        matrix,
        "matrix_preflight",
        lambda *args: {"micro_pairs": 4, "checkpoint_bytes": 1},
    )
    monkeypatch.setattr(
        matrix,
        "lock_plan",
        lambda *args: {
            "training_steps": 8192,
            "matrix_seconds_by_tier_including_reserve": {"8192": 1},
        },
    )
    monkeypatch.setattr(matrix, "check_remaining_pair", lambda *args: None)
    calls = []

    def probe(market, work, identity, micro, device):
        calls.append(identity["arm"])
        return {"seen_window_fit": identity["arm"] == "local"}

    monkeypatch.setattr(matrix, "run_probe", probe)
    monkeypatch.setattr(
        matrix,
        "train",
        lambda *args: pytest.fail("formal training started after failed fit"),
    )
    with pytest.raises(RuntimeError, match="direct failed"):
        matrix.run_matrix(
            SimpleNamespace(action="run"), None, tmp_path, {}, torch.device("cpu"), {}
        )
    assert calls == ["local", "direct"]
    assert json.loads((tmp_path / "direct/loss-balance.json").read_text()) == {}


def test_final_confirmation_remains_recognized_after_deadline(tmp_path, monkeypatch):
    code = tmp_path / "code"
    save_json(code / "release.json", {"synthetic": True})
    monkeypatch.setattr(matrix, "ROOT", code)
    work = tmp_path / "work"
    for name in (
        "plan",
        "preflight",
        "wall-clock",
        "loss-balance",
        "qualification",
        "initialization-plan",
    ):
        save_json(work / (name + ".json"), {})
    decision = work / "local/download/confirmation.json"
    save_json(decision, {"confirmed": {"1": {"65-256": ["price", "turn"]}}})
    report = decision.parent / "final-review.tar.gz"
    report.write_bytes(b"synthetic inner report")
    save_json(report.with_name(report.name + ".json"), {})
    matrix.combined_review(work, decision, "final")
    matrix.combined_review(work, decision, "final")
    budget.budget_stop(work, "synthetic stop after final completion")
    stop = json.loads((work / "download/time-budget-stop.json").read_text())
    assert "final" in stop["completed_scientific_stages"]
