import copy
import json
import numpy as np
from pathlib import Path
import pytest
import torch
from src.cases import build, check, labels, deviations, support
from src.retrieve import (
    rank,
    rule_scores,
    blank_model,
    assess,
    curves,
    similarities,
    decide,
)
from src.run import fingerprint, load_parent, sha
from src.layout import Anchored

D = json.loads((Path(__file__).parents[1] / "configs/design.json").read_text())
tiny = dict(D, n=24, boot=80, panels=dict(bag=8170, independent=8171, legs=8172))
torch.set_num_threads(2)


def test_counts_hand_example():
    y = np.r_[0, np.ones(3), -np.ones(9), np.ones(100), -np.ones(398), 0.0]
    assert len(y) == 512
    x = np.diff(y)
    code, duration, turn = labels(x, D["thresholds"], True)
    assert code == 6 and duration == 398 and turn == 3
    assert labels(-x, D["thresholds"]) == 2
    assert np.allclose(deviations(3 * x + 5), 3 * y[1:-1])


def test_design_is_disjoint():
    assert D["design"][0] not in D["panels"].values()
    assert min(support(D)["counts"]) >= 200


@pytest.mark.parametrize("kind", ["legs", "bag", "independent"])
def test_generation_and_chronology(kind):
    b = build(kind, tiny)
    assert np.all(b["start"][:, 1:] + 511 < b["start"][:, :1])
    assert np.all(b["level"][:, 1:] != b["level"][:, :1])
    assert np.all(np.linalg.norm(b["x"][:, 1:] - b["x"][:, :1], axis=-1) > 0.1)
    assert np.unique(b["x"].reshape(-1, 511), axis=0).shape[0] == 9 * tiny["n"]
    if kind != "independent":
        assert np.max(np.ptp(np.sort(b["x"][:, 1:]), axis=1)) < 1.0e-6
    else:
        assert np.min(np.ptp(b["summary"][:, 1:], axis=1)) > 1.0e-6
    invalid = copy.deepcopy(b)
    invalid["start"][0, 0] = invalid["start"][0, 1] + 511
    with pytest.raises(ValueError):
        check(invalid, kind, tiny)
    repeated = build(kind, tiny)
    for k in b:
        assert np.array_equal(b[k], repeated[k])


def test_query_and_hard_twin_scoring():
    b = build("bag", tiny)
    y = b["labels"]
    oracle = rule_scores(y)
    correct = rank(oracle, b["answer"], y)
    assert all((col == 1).all() for col in correct.values())
    z = rank(np.zeros_like(oracle), b["answer"], y)
    assert (z["hit"] == 1 / 8).all() and all(
        (v == 0.5).all() for k, v in z.items() if k != "hit"
    )
    q = y.copy()
    q[:, 0] ^= 2
    bad = rank(rule_scores(q), b["answer"], y)
    assert not bad["hit"].any() and not bad["duration"].any()
    assert (bad["order"] == 1).all() and (bad["crossing"] == 1).all()


def test_frozen_and_control(tmp_path):
    model = blank_model(dict(seed=829, mode="split"), tiny)
    f = tmp_path / "test.pt"
    torch.save(
        dict(model=model.state_dict(), name="42-split", steps=2048, readers={}), f
    )
    meta = dict(weights=sha(f), final=fingerprint(model))
    got, _ = load_parent(f, "42-split", meta, tiny)
    assert not got.training and not any(p.requires_grad for p in got.parameters())
    with pytest.raises(ValueError):
        load_parent(f, "42-split", dict(meta, weights="bad"), tiny)
    paths = build("bag", tiny)
    v = curves(got, model, paths, 0)
    assert np.allclose(v["address"], v["simple"], atol=2e-6)
    assert np.allclose(v["address"], v["initial_address"])
    assert np.array_equal(v["slot"], v["initial_slot"])
    assert v["raw"].shape == (24, 9, 192)
    z = torch.from_numpy(v["raw"]).reshape(-1, 192).clone()
    paths["x"].fill(0.0)
    assert np.allclose(
        Anchored(got, True).decode(z).numpy().reshape(24, 9, 511),
        v["decoded"],
        atol=1e-5,
    )


def test_no_answer_or_query_phase_in_candidates():
    model = blank_model(dict(seed=75, mode="plain"), tiny)
    b = build("independent", tiny)
    normal = curves(model, model, b, 0)
    shifted = curves(model, model, b, 1)
    b["answer"] = (b["answer"] + 1) % 8
    b["labels"].fill(-1)
    other = curves(model, model, b, 0)
    for k, v in normal.items():
        assert np.array_equal(v[:, 1:], shifted[k][:, 1:])
        assert np.array_equal(v, other[k])
    assert np.array_equal(similarities(normal)["raw"], similarities(other)["raw"])


def test_scoring_replay_and_gates():
    models = {}
    for seed in (42, 43):
        net = blank_model(dict(seed=seed, mode="split"), tiny)
        records = {}
        for kind in tiny["panels"]:
            b = build(kind, tiny)
            m = assess(net, net, b, kind, tiny)
            if kind != "legs":
                assert m["metrics"]["rule_price"]["hit"] == 1
            if kind != "independent":
                assert m["metrics"]["summary"]["hit"] == 0.125
            assert m == json.loads(json.dumps(m, allow_nan=False))
            assert m["contrasts"]["decoded"]["gains"]["initial"]["mean"] == 0
            records[kind] = m
        models[f"{seed}-split"] = records
    for d in decide(models, tiny).values():
        assert not any(o["superior"] for o in d.values())
