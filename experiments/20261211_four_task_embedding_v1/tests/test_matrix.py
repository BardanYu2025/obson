import json
from types import SimpleNamespace
import pytest
from src import matrix, cli
from src.common import save_json


@pytest.mark.parametrize("fit_pass", [True, False])
def test_two_seed_orchestration_and_failed_fit_never_drops_tasks(
    tmp_path, monkeypatch, fit_pass
):
    weights = [0.6, 0.15, 0.1, 0.15]
    for name in (
        "plan.json",
        "wall-clock.json",
        "qualification.json",
        "preflight.json",
        "loss-balance.json",
        "initialization-plan.json",
    ):
        save_json(tmp_path / name, {"fixture": True})
    monkeypatch.setattr(matrix, "calibrate", lambda *a: {"weights": weights})
    monkeypatch.setattr(
        matrix, "verify_initializations", lambda *a: {"42": "a", "43": "b"}
    )
    monkeypatch.setattr(
        matrix, "matrix_preflight", lambda *a: {"micro_pairs": 2, "checkpoint_bytes": 1}
    )
    monkeypatch.setattr(
        matrix,
        "lock_plan",
        lambda *a: {
            "training_steps": 8192,
            "matrix_seconds_by_tier_including_reserve": {"8192": 100},
        },
    )
    monkeypatch.setattr(matrix, "check_remaining_pair", lambda *a: None)
    monkeypatch.setattr(matrix, "run_probe", lambda *a: {"seen_window_fit": fit_pass})
    runs = []

    def train(market, work, identity, seed, micro, device, plan):
        assert (
            identity["loss_weights"] == weights and identity["training_steps"] == 8192
        )
        runs.append((identity["arm"], seed))
        save_json(
            work / f"seed-{seed}/initialization.json",
            {"learned_parameter_sha256": identity["paired_initializations"][str(seed)]},
        )

    def score(market, work, identity, seed, device, split):
        save_json(work / f"seed-{seed}/development/metrics.json", {})

    monkeypatch.setattr(matrix, "train", train)
    monkeypatch.setattr(cli, "score_seed", score)
    monkeypatch.setattr(matrix, "export", lambda *a: None)
    monkeypatch.setattr(matrix, "review_package", lambda *a: None)
    monkeypatch.setattr(matrix, "combined_review", lambda *a: None)
    args = SimpleNamespace(action="run", confirm_if_qualified=True)
    if not fit_pass:
        with pytest.raises(RuntimeError, match="fit gate"):
            matrix.run_matrix(
                args,
                None,
                tmp_path,
                {"release": "synthetic"},
                None,
                {"confirmable_periods": [1, 5]},
            )
        assert runs == []
    else:
        matrix.run_matrix(
            args,
            None,
            tmp_path,
            {"release": "synthetic"},
            None,
            {"confirmable_periods": [1, 5]},
        )
        assert runs == [("local", 42), ("local", 43)]
        decision = json.loads(
            (tmp_path / "download/development-decision.json").read_text()
        )
        assert decision["tasks_every_update"] == [
            "reconstruction",
            "difference",
            "similarity",
            "masked_reconstruction",
        ]
        assert not decision["automatic_extension"]
