import json
import pytest
import torch

from src.common import DESIGN, save_json
from src.evaluate import full_ranges, primary_verdict
from src.runtime import update
from test_autoencoder import fixture, tiny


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
