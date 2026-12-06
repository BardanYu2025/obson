"""Regression checks for saturated turns, qualified sampling and reporting boundaries."""

import numpy as np
import pytest
import torch

from src import train
from src.data import mask_pair, minute_rows, second_view
from src.dataset import Corpus, make_shard
from src.evaluation import compare, score, slices
from src.sampling import BalancedPool, eligibility
from src.training import price_loss, turn_log_probabilities
from src.views import blank_stats, sample


def test_turns_match_probability_model_and_keep_extreme_gradients():
    v = torch.tensor(
        [[-2.0, -0.2, 0.0, 0.7, 2.0]], dtype=torch.float64, requires_grad=True
    )
    p = torch.stack((-v, torch.full_like(v, 0.5), v), -1).softmax(-1)
    pk = p[:, :-1, 2] * p[:, 1:, 0]
    vl = p[:, :-1, 0] * p[:, 1:, 2]
    expected = torch.stack((1 - pk - vl, pk, vl), -1).log()
    logp = turn_log_probabilities(v)
    torch.testing.assert_close(logp, expected)
    torch.testing.assert_close(
        torch.autograd.grad(logp.sum(), v)[0], torch.autograd.grad(expected.sum(), v)[0]
    )
    for moves, label in [
        ([-1000.0, 1000.0], 1),
        ([1000.0, -1000.0], 2),
        ([1000.0, -1000.0], 0),
    ]:
        legs = torch.tensor([moves], dtype=torch.float64, requires_grad=True)
        logs = turn_log_probabilities(legs)
        torch.testing.assert_close(
            logs.exp().sum(-1), torch.ones(1, 1, dtype=torch.float64)
        )
        (grad,) = torch.autograd.grad(-logs[0, 0, label], legs)
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0.9


@pytest.mark.parametrize("orientation", [1, -1])
def test_full_loss_raises_the_predicted_trough_or_lowers_the_predicted_peak(
    orientation,
):
    class IdentityDecoder:
        def decode(self, state, address):
            logs = (state / 100).log().unsqueeze(-1).expand(-1, -1, 4)
            return logs, state.new_zeros(1, 64, 3)

    close = torch.full((1, 64), 100.0, dtype=torch.float64)
    close[0, 1] -= orientation * 10.0
    close.requires_grad_()
    truth = torch.full((1, 64, 7), 100.0, dtype=torch.float64)
    truth[0, 1, :4] += orientation * 10.0
    y = dict(
        truth=truth,
        clean=torch.arange(64)[None] < 3,
        tick=torch.ones(1, dtype=torch.float64),
        anchor=torch.tensor([100.0], dtype=torch.float64),
        wall=torch.arange(64)[None],
    )
    stats = dict(y_mu=torch.zeros(4, 9), y_sd=torch.ones(4, 9), price_scale=0.005)

    def term(weights):
        return price_loss(
            IdentityDecoder(),
            close,
            None,
            y,
            dict(stats, class_weights=weights),
            "delta",
        )

    weights = torch.ones(3, dtype=torch.float64)
    isolated = (term(weights) - term(weights * 0)) / 0.15
    (g,) = torch.autograd.grad(isolated, close)
    assert isolated.item() == pytest.approx(40.0001497022)
    assert g[0, 1].item() * orientation == pytest.approx(-3.9998502993)


def test_every_hierarchy_level_is_uniform_after_filtering():
    def runs(*ranges):
        return [np.array(ranges, dtype=np.int32)]

    cells = {
        ("A", "a", 1): runs((0, 0, 10), (1, 20, 50)),
        ("A", "a", 2): runs((1, 50, 60)),
        ("A", "b", 4): runs((2, 0, 3)),
        ("B", "c", 1): runs((3, 0, 1000)),
    }
    p = BalancedPool(cells)
    np.testing.assert_allclose(
        np.diff(np.r_[0.0, p.cdf]), [1 / 32, 3 / 32, 1 / 8, 1 / 4, 1 / 2]
    )
    assert p.summary()["products"] == {"A": 53, "B": 1000}


def test_index_matches_actual_view_at_each_endpoint_across_missing_minutes(tmp_path):
    starts = int(np.datetime64("2022-07-04T21:00", "m").astype(int))
    times = starts + np.arange(330)
    vals = np.ones((len(times), 7))
    vals[:, :4] = [100, 101, 99, 100]
    vals[98:121, 4:] = np.nan
    vals[192:195, 1] = 0
    vals[271] = [100, 100, 100, 100, 0, 8, 8]
    days = np.unique(times // 1440)
    groups, _ = make_shard(
        tmp_path / "s0000",
        dict(id=0, product="ag", contract="SHFE.ag202312", symbol="SHFE.ag2312"),
        times,
        vals,
        times,
        days,
        np.ones_like(days),
    )
    import json

    (tmp_path / "catalogue.json").write_text(json.dumps({"groups": groups}))
    sh = Corpus(tmp_path).shard(0)
    masks = eligibility(sh, len(sh.time), True)
    stats = blank_stats()
    rng = np.random.default_rng(72)
    for end in range(65, len(sh.time)):
        if not sh.flags[end, 1]:
            assert not any(x[end] for x in masks.values())
            continue
        s = sample(sh, end, stats)
        rows = minute_rows(s)
        valid = np.isfinite(s.target[rows, 0]).any()
        assert masks["similar"][end] == (
            valid and second_view(s, stats, rng) is not None
        )
        assert masks["mask"][end] == (valid and mask_pair(sh, end, rng) is not None)
        assert masks["delta"][end] == (
            valid
            and sh.flags[end - 1, 1]
            and sh.time[end] - sh.time[end - 1] == 1
            and sh.segment[end - 1] == sh.segment[end]
        )
    assert not {"delta", "mask", "similar"}.intersection(
        eligibility(sh, len(sh.time), False)
    )


def test_turn_diagnostics_and_center_buckets():
    wave = np.tile([100.0, 102.0, 100.0, 100.0, 99.0, 101.0, 99.0, 98.0], 8)
    truth = np.broadcast_to(wave[None, :, None], (1, 64, 4)).copy()
    wall = np.arange(64)[None, :]
    tick = np.ones(1)

    def scores(pred):
        return score(
            pred, truth, wall, np.array([100.0]), tick, np.array([1]), train.CFG
        )

    perfect = scores(truth)
    diag = perfect["interior"]["price_at_turn"]
    assert (
        diag["center_four_hits"] == perfect["interior"]["turns"]
        and diag["hits_with_either_leg_below_half_tick"] == 0
    )
    shallow = truth * 0.01 + 190.0
    s = scores(shallow)
    assert s["interior"]["hits"] == perfect["interior"]["hits"]
    assert s["interior"]["price_at_turn"]["center_four_hits"] == 0
    assert (
        s["interior"]["price_at_turn"]["hits_with_either_leg_below_half_tick"]
        == s["interior"]["hits"]
    )
    ages = slices(
        dict(price=truth, truth=truth, wall=wall, tick=tick, source=np.array([0])),
        ["ag"],
    )["age"]
    for k in ("true_turns", "hits", "calls", "center_four_and_turn_hits"):
        assert sum(x[k] for x in ages.values()) == perfect["turns"]
    import copy

    changed = copy.deepcopy(perfect)
    changed["interior"]["price_at_turn"]["center_four_hits"] = 0
    assert compare(perfect, changed, train.CFG) == compare(perfect, perfect, train.CFG)
