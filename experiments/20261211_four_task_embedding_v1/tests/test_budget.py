import json
import sys
import time

import pytest
import torch

from src import budget, supervise
from src.common import DESIGN, save_json
from src.evaluate import full_ranges, primary_verdict
from src.runtime import update
from test_autoencoder import fixture, tiny


def test_one_clock_immutable_score_blind_pairing(tmp_path, monkeypatch):
    started = 1000.0
    ident = {"release": "sealed"}
    ck = budget.open_clock(tmp_path, "sealed", started)
    assert budget.open_clock(tmp_path, "sealed", started + 3600) == ck
    monkeypatch.setattr(budget.time, "time", lambda: started + 60)
    card = {"p90_seconds": 1.4, "micro_pairs": 8, "checkpoint_write_hash_seconds": 3.1}
    save_json(tmp_path / "preflight.json", card)
    plan = budget.lock_plan(tmp_path, card, ident)
    estimates = plan["matrix_seconds_by_tier_including_reserve"]
    steps = plan["training_steps"]
    eligible = [
        int(k)
        for k, t in estimates.items()
        if t <= plan["remaining_at_selection_seconds"]
    ]
    assert steps == max(eligible) and plan[
        "guarded_seconds_per_update"
    ] == pytest.approx(1.4 * 1.2)
    monkeypatch.setattr(budget.time, "time", lambda: ck["deadline_unix"] - 2)
    assert budget.lock_plan(tmp_path, card, ident) == plan
    with pytest.raises(budget.TimeBudgetExceeded):
        budget.check_next_block(plan, 256)
    assert (
        budget.choose_plan(card, ck["deadline_unix"], ck["deadline_unix"] - 100)[
            "training_steps"
        ]
        is None
    )
    plan["training_steps"] = 32768 if steps != 32768 else 8192
    save_json(tmp_path / "plan.json", plan)
    with pytest.raises(ValueError, match="Immutable"):
        budget.lock_plan(tmp_path, card, ident)


def test_no_clock_rewind_after_plan_and_budget_boundaries(tmp_path):
    save_json(tmp_path / "plan.json", {})
    with pytest.raises(ValueError, match="clock"):
        budget.open_clock(tmp_path, "sealed", 10)
    card = {"p90_seconds": 2.0, "micro_pairs": 2, "checkpoint_write_hash_seconds": 2.0}
    plan = budget.choose_plan(card, 200000, 0)
    minimum = plan["matrix_seconds_by_tier_including_reserve"]["8192"]
    assert budget.choose_plan(card, minimum, 0)["training_steps"] == 8192
    assert budget.choose_plan(card, minimum - 1, 0)["training_steps"] is None
    with pytest.raises(ValueError, match="tier"):
        budget.training_steps({"training_steps": 7000})


def test_scheduler_reaches_the_selected_endpoint():
    torch.manual_seed(2)
    net = tiny()
    opt = torch.optim.AdamW(net.parameters())
    for steps in (8192, 24576):
        update(
            net,
            opt,
            fixture(),
            steps,
            1,
            torch.device("cpu"),
            addresses=[(0, 0), (0, 20)],
            target_steps=steps,
        )
        assert opt.param_groups[0]["lr"] == pytest.approx(DESIGN["lr"] * 0.1)


def test_watchdog_kills_worker_and_its_subprocess(tmp_path, monkeypatch):
    monkeypatch.setitem(DESIGN, "grace_seconds", 0.35)
    marker = tmp_path / "leak"
    script = "import time,pathlib,sys;time.sleep(1.7);pathlib.Path(sys.argv[1]).write_text('leaked')"
    parent = "import sys,subprocess,time,signal;signal.signal(signal.SIGTERM,signal.SIG_IGN);subprocess.Popen([sys.executable,'-c',sys.argv[1],sys.argv[2]]);time.sleep(60)"
    start = time.monotonic()
    assert (
        supervise.bounded_process(
            [sys.executable, "-c", parent, script, str(marker)],
            tmp_path,
            time.time() + 0.85,
        )
        == 124
    )
    assert time.monotonic() - start < 2.0
    time.sleep(1)
    assert not marker.exists()
    stopped = json.loads((tmp_path / "download/time-budget-stop.json").read_text())
    assert (
        stopped["completed_scientific_stages"] == {}
        and stopped["latest_checkpoints"] == {}
    )


def test_primary_requires_both_seeds_and_the_predeclared_distance():
    def result(price, turn):
        return {
            "1": {
                "bands": {
                    "65-256": {
                        "status": "scored",
                        "turn_available": True,
                        "price": price,
                        "turn": turn,
                        "wicks": False,
                    }
                }
            }
        }

    assert (
        primary_verdict([result(True, True), result(True, True)])["status"]
        == "joint_price_and_turn_pass"
    )
    assert (
        primary_verdict([result(True, False), result(False, True)])["status"]
        == "joint_gate_not_met"
    )
    assert primary_verdict([result(True, True)])["status"] == "insufficient_support"
    bands = {k: ["price", "turn"] for k in ("1-16", "17-64", "65-256", "257-511")}
    assert full_ranges({"1": bands})["1"] == {
        "price": False,
        "turn": True,
        "wicks": False,
    }


def test_preflight_only_has_no_automatic_training(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(supervise, "release", lambda: "sealed")
    monkeypatch.setattr(
        sys, "argv", ["src.supervise", "preflight", "--work", str(tmp_path)]
    )
    monkeypatch.setattr(
        supervise,
        "bounded_process",
        lambda cmd, work, deadline: calls.append((cmd, work, deadline)) or 0,
    )
    assert supervise.main() == 0
    assert calls[0][0][2] == "preflight" and calls[0][1] == tmp_path
    assert (tmp_path / "wall-clock.json").exists()


def test_fit_control_is_train_only_and_does_not_move_formal_weights(
    tmp_path, monkeypatch
):
    import numpy as np
    from src import probe

    m = fixture()
    part = m.bars.copy()
    m.runs = [
        [str(i), f"contract{i}", 1, "train", i * len(part), len(part)] for i in range(4)
    ]
    m.bars = np.concatenate([np.roll(part.copy(), i * 41) for i in range(4)])
    for i in range(4):
        m.bars["time"][i * len(part) : (i + 1) * len(part)] = part["time"] + i * 6000
    m.receipt = "synthetic"
    rows = [(i, 0) for i in range(4)]
    m.panel = lambda split, per, cap: rows
    monkeypatch.setattr(probe, "ROOT", tmp_path)
    save_json(tmp_path / "configs/probe.json", {"catalog": "synthetic", "pairs": rows})
    monkeypatch.setitem(DESIGN, "probe_steps", 2)
    seeds = []

    def initialize(seed, device, arm="local", loss_weights=None):
        seeds.append(seed)
        torch.manual_seed(seed)
        n = tiny(arm, loss_weights)
        return n, torch.optim.AdamW(n.parameters())

    monkeypatch.setattr(probe, "init", initialize)
    for _ in range(2):
        probe.run_probe(m, tmp_path, {"test": 1}, 2, torch.device("cpu"))
    record = json.loads((tmp_path / "fit-control.json").read_text())
    assert seeds == [6301] and not record["selection_use"] and record["steps"] == 2
    assert record["before"]["correct_state"]["n"] == 2048
    assert set(record["after"]) == {"rotated_state", "correct_state"}
    assert not list(tmp_path.glob("seed-*"))


def test_confirmation_checks_both_seeds_and_opens_only_eligible_scope(
    tmp_path, monkeypatch
):
    from src import cli
    from src.common import sha

    folder = tmp_path / "download"

    def level():
        return {
            "bands": {
                "65-256": {
                    "status": "scored",
                    "turn_available": True,
                    "price": True,
                    "turn": True,
                    "wicks": False,
                }
            }
        }

    dev = {"1": level(), "15": level()}
    allowed = {"1": {"65-256": ["price", "turn"]}}
    ident = {"test": 1}
    save_json(
        folder / "development-decision.json",
        {"identity": ident, "confirmable_scope": allowed},
    )
    members = {"decision.json": sha(folder / "development-decision.json")}
    for seed in DESIGN["seeds"]:
        f = tmp_path / f"seed-{seed}/development/metrics.json"
        save_json(f, dev)
        members[f"seed-{seed}/metrics.json"] = sha(f)
    save_json(folder / "development-review.tar.gz.json", {"members": members})
    opened = []

    def score(m, work, identity, seed, device, split, scope):
        assert scope == allowed and split == "final"
        opened.append(seed)
        return {"1": level()}

    monkeypatch.setattr(cli, "score_seed", score)
    monkeypatch.setattr(cli, "review_package", lambda *a: None)
    cli.confirm(None, tmp_path, ident, None, {"confirmable_periods": [1, 5]})
    assert opened == [42, 43]
    assert (
        json.loads((folder / "confirmation.json").read_text())[
            "primary_one_minute_65_to_256"
        ]
        == "confirmed"
    )
    save_json(tmp_path / "seed-42/development/metrics.json", {})
    with pytest.raises(ValueError, match="changed"):
        cli.confirm(None, tmp_path, ident, None, {"confirmable_periods": [1, 5]})


def test_resume_budget_uses_saved_steps_and_does_not_reset_horizon(
    tmp_path, monkeypatch
):
    card = {"p90_seconds": 2.0, "micro_pairs": 8, "checkpoint_write_hash_seconds": 4.0}
    p = budget.choose_plan(card, 100000, 0)
    target = p["training_steps"]
    assert target in DESIGN["step_tiers"]
    monkeypatch.setattr(budget.time, "time", lambda: 75000)
    with pytest.raises(budget.TimeBudgetExceeded, match="both locked"):
        budget.check_remaining_pair(tmp_path, p)
    for arm in DESIGN["arms"]:
        save_json(tmp_path / arm / "fit-control.json", {"complete": True})
        for seed in DESIGN["seeds"]:
            save_json(
                tmp_path / arm / f"seed-{seed}/latest.json", {"step": target - 256}
            )
    budget.check_remaining_pair(tmp_path, p)
    assert p["training_steps"] == target
    save_json(tmp_path / "local/seed-42/latest.json", {"step": target + 256})
    with pytest.raises(ValueError, match="outside"):
        budget.check_remaining_pair(tmp_path, p)
