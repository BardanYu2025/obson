import copy
import json
from pathlib import Path
import torch
import pytest
from src.run import paired
from src.signals import crop, make, normalize, pack
from src.fresh import fresh_pairs, turn, detail, vote, basis_report
from src.fit import init, train_one
from src.decision import contrast, decision

D = json.loads((Path(__file__).parents[1] / "configs/design.json").read_text())


@pytest.mark.parametrize("mode", ["static", "channel", "band", "both"])
def test_subspace_and_training(mode):
    cfg = copy.deepcopy(D)
    seed = 567
    base, ref = paired(seed, cfg)
    net, t, opt = init(seed, "cpu", cfg, mode)
    data = pack(*make(1620, 2, 8))
    assert torch.equal(net.enc(data[0]), ref.enc(data[0]))
    train_one(net, t, opt, data, (1, 1), cfg, True, True)
    e = net.enc
    with torch.no_grad():
        if hasattr(e, "channel"):
            assert e.channel[:, 1:].abs().sum() > 0
            e.channel.normal_()
        if hasattr(e, "band"):
            assert e.band[:, 1:].abs().sum() > 0
            assert e.band[65:, 2].abs().sum() == 0
            e.band.normal_()
        v = torch.randn(18, 192)
        h = torch.randn(18, 512, 3)
        assert torch.allclose(e.encode_fields(e.decode_fields(v)), v, atol=6e-6)
        left = (e.encode_fields(h) * v).sum()
        right = (e.decode_fields(v) * h).sum()
        assert torch.isclose(left, right, atol=0.0001)
        r = basis_report(net)
        assert r["roundtrip_max"] < 1e-5
        assert (r["shift_residual"] < 2e-6) == (mode in ["static", "channel"])


def test_original_questions_and_fresh():
    for j in range(3):
        x, start = fresh_pairs(D, j)
        short = crop(x, start)
        assert torch.equal(short, crop(x[:, 8:], start - 8))
        assert torch.equal(short[::2, 0], short[1::2, 0]) and torch.equal(
            short[::2, -1], short[1::2, -1]
        )
        truth = normalize(short)[0][:, :, 3].reshape(-1, 2, 64)
        assert (vote(truth, truth)[1] == 1).all()
        assert (vote(truth.flip(1), truth)[1] == 0).all()
        assert (vote(truth[:, 0:1].expand_as(truth), truth)[1] == 0.5).all()


def test_detail_counts_and_direction():
    x = torch.tensor([0.0, 1.0, -2.0, 2.0, 2.0, 1.0])[None, None]
    assert turn(x).flatten().tolist() == [1.0, -1.0, 0.0, 0.0]
    assert detail(x, x)["f1"] == 1.0
    assert detail(-x, x)["correct"] == 0
    d = detail(x * 0, x)
    assert d["missed"] == 2 and d["extra"] == 0 and d["f1"] == 0
    assert d["delta_mae"] == pytest.approx(1.8)


def test_gates_do_not_select_post_hoc():
    keys = D["questions"]
    good = dict(
        direct=0.92,
        query=0.8,
        shift=0.82,
        window_average=0.81,
        marker_average=0.79,
        wrong=0.5,
        shuffled=0.5,
    )
    known = dict(
        questions={k: dict(mean=good, top1=0.7) for k in keys},
        diversity=dict(x=dict(rank=20, sd=0.5)),
    )
    rows = {
        k: dict(mean_accuracy=0.78, mean_flip=0.03, per_pair_accuracy=[0.78] * 32)
        for k in keys
    }
    a = dict(
        metrics=known,
        offsets=rows,
        fresh=dict(rows, detail=dict(delta_mae=0.10, f1=0.5, close_mae=0.2)),
    )
    b = copy.deepcopy(a)
    b["fresh"]["order"] = dict(
        mean_accuracy=0.81, per_pair_accuracy=[0.81] * 32, mean_flip=0.03
    )
    b["fresh"]["detail"]["delta_mae"] = 0.097
    assert contrast(b, a, D)["passed"]
    batches = {
        str(seed): {
            arm: copy.deepcopy(a if arm.startswith("static") else b)
            for arm in D["arms"]
        }
        for seed in D["seeds"]
    }
    assert decision(batches, D)["both_recipes"]
    batches["43"]["both_replay"]["fresh"]["detail"]["f1"] = 0.46
    assert not decision(batches, D)["both_recipes"]
    b["fresh"]["order"]["mean_flip"] = 0.11
    assert not contrast(b, a, D)["passed"]
