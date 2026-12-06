from copy import deepcopy

import numpy as np
import pytest
import torch

from src import decision, runtime, train, training
from src.common import json_file, read_json
from src.model import Embedding
from src.views import blank_stats


def test_wider_model_keeps_initial_function_and_parent_rng():
    model = Embedding("moe", blank_stats(), 42)
    before = sum(p.numel() for p in model.parameters())
    rng = torch.get_rng_state().clone()
    model.add_minute_writer(3072, 42)
    assert torch.equal(rng, torch.get_rng_state())
    assert before == 50_023_747
    assert (
        sum(p.numel() for p in model.minute_writer.parameters())
        == (768 + 1) * 3072 + (3072 + 1) * 3072 + (3072 + 1) * 6
    )
    local = torch.randn(1, 16, 4, 768)
    detail = model.minute_writer(local)
    assert detail.shape == (1, 16, 4, 6) and detail.count_nonzero() == 0
    detail.sum().backward()
    assert model.minute_writer[-1].weight.grad.abs().sum() > 0
    with torch.no_grad():
        model.minute_writer[-1].weight.normal_()
        ordered = model.minute_writer(local).flatten(-2)
        exchanged = model.minute_writer(local[:, :, [1, 0, 2, 3]]).flatten(-2)
        torch.testing.assert_close(ordered[:, :, :6], exchanged[:, :, 6:12])
        assert not torch.equal(ordered[:, :, :6], ordered[:, :, 6:12])


@pytest.mark.parametrize("col,weight", [(30, 0.6), (31, 0.25), (46, 0.25), (47, 0.15)])
def test_order_ticks_age_and_mask(col, weight):
    actual = torch.ones(1, 63, dtype=torch.double)
    predicted = actual.clone()
    predicted[:, col : col + 2] = -1
    valid = torch.zeros(1, 62, dtype=torch.bool)
    valid[:, [0, 38, 57, col]] = True
    predicted.requires_grad_()
    loss = training.minute_order_loss(predicted, actual, valid, [0.6, 0.25, 0.15])
    assert loss.item() == pytest.approx(weight / 2)
    loss.sum().backward()
    assert (predicted.grad[0, col : col + 2] < 0).all()
    assert predicted.grad[0, :5].abs().sum() == 0
    assert (
        training.minute_order_loss(
            predicted, actual, valid & False, [0.6, 0.25, 0.15]
        ).item()
        == 0
    )


def test_peak_valley_and_flat_supervision():
    actual = torch.zeros(3, 63)
    actual[:2, 30:32] = torch.tensor([[1.0, -1.0], [-1.0, 1.0]])
    pred = -actual.clone()
    pred[2, 30:32] = torch.tensor([-1.0, 1.0])
    keep = torch.zeros(3, 62, dtype=torch.bool)
    keep[:, 30] = True
    pred.requires_grad_()
    training.minute_order_loss(pred, actual, keep, [0.6, 0.25, 0.15]).sum().backward()
    assert torch.equal(
        pred.grad[:, 30:32].sign(),
        torch.tensor([[-1.0, 1.0], [1.0, -1.0], [-1.0, 1.0]]),
    )
    assert torch.all(
        training.minute_order_loss(actual, actual, keep, [0.6, 0.25, 0.15]) == 0
    )


def test_development_rules_and_factorial(tmp_path):
    cfg = runtime.CFG
    s = dict(
        windows=512,
        bars=32768,
        four_hits=2000,
        flat_false=0.3,
        level_rmse_bp=10,
        price_mae=[0.001] * 4,
        price_over_flat=[0.5] * 4,
        span_fraction=0.8,
        correlation=0.9,
        direction=0.6,
        four_by_week={str(i): [64, 8] for i in range(11)},
        interior=dict(
            turns=10781,
            hits=1000,
            called=5000,
            false=4000,
            weekly={str(i): [80, 10] for i in range(11)},
            price_at_turn=dict(hits_with_either_leg_below_half_tick=100),
        ),
        seam=dict(turns=1123, false=100),
        slices={"age": {"33-64": dict(true_turns=5966, hits=800, calls=2000)}},
    )
    a = deepcopy(s)
    a["four_hits"] += 1639
    a["interior"].update(hits=1540, called=5540)
    a["slices"]["age"]["33-64"]["hits"] += 299
    for i in range(8):
        a["four_by_week"][str(i)][1] += 1
        a["interior"]["weekly"][str(i)][1] += 1
    quotes = {k: np.ones(1) for k in cfg["panel_keys"]}
    quotes.update(truth=np.ones((1, 64, 4)), price=np.ones((1, 64, 4)))

    def assess(same=False):
        return decision.targeted(42, s, a, quotes, quotes, cfg, same)

    assert assess()["pass"]
    a["slices"]["age"]["33-64"]["hits"] -= 1
    assert not assess()["pass"]
    a["slices"]["age"]["33-64"]["hits"] += 1
    a["four_hits"] = s["four_hits"] - 327
    assert assess(True)["pass"] and not assess()["pass"]
    a["four_hits"] -= 1
    assert not assess(True)["pass"]
    effects = decision.factorial(dict(control=s, memory=a, order=a, combined=a))
    assert effects["interaction"]["far"] == -299
    ok = {
        str(seed): {
            v: {
                "parent": dict(seed=seed, **{"pass": True}),
                "control": dict(seed=seed, **{"pass": v == "order"}),
            }
            for v in cfg["variants"]
        }
        for seed in cfg["seeds"]
    }
    assert decision.conclude(ok, cfg)["qualified_variants"] == ["order"]
    ok["43"]["order"]["control"]["pass"] = False
    assert not decision.conclude(ok, cfg)["qualified_variants"]
    del ok["43"]["memory"]
    with pytest.raises(ValueError):
        decision.conclude(ok, cfg)

    # Exercise the production eight-way aggregation, including the equal-exposure lock.
    runs, download = tmp_path / "runs", tmp_path / "download"
    sources, completed = {}, {}
    for seed in cfg["seeds"]:
        for v in cfg["variants"]:
            k = f"{v}-{seed}"
            folder = runs / k
            json_file(folder / "scores.json", a if v != "control" else s)
            runtime.save_prices(folder / "endpoint-evidence.npz", quotes)
            if v == "control":
                json_file(folder / "parent-scores.json", s)
                runtime.save_prices(folder / "parent-prices.npz", quotes)
            sources[k] = {"parent": str(seed), "parent_prices": "synthetic"}
            completed[k] = {"exposure": str(seed)}
    train.summarize(tmp_path, download, sources, completed, {}, {})
    result = read_json(download / "minute-memory-decision.json")
    assert not result["qualified_variants"] and len(result["per_seed"]["43"]) == 4
    with np.load(download / "minute-memory-prices.npz") as rows:
        assert set(cfg["panel_keys"]) | set(completed) | {
            "parent_42",
            "parent_43",
        } == set(rows.files)
    completed["combined-43"]["exposure"] = "different"
    with pytest.raises(ValueError, match="training addresses"):
        train.summarize(tmp_path, download, sources, completed, {}, {})
