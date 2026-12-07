import numpy as np
import pytest
import torch
from torch.nn import functional as F

from src.common import DESIGN
from src.data import features
from src.loss import (
    age_weights,
    compose,
    field_losses,
    mixed_loss,
    pair_losses,
    turn_budget,
)
from src.model import Encoder, Learner
from src.prepare import BAR, aggregate, minute_scope
from src.readout import QuoteReader, quotes, targets
from src.score import metrics, score


def bars(n=513):
    rng = np.random.default_rng(41)
    v = np.empty(n, dtype=BAR)
    v["time"] = np.arange(n)
    o = 15000 + np.cumsum(rng.integers(-5, 6, n))
    c = o + rng.integers(-3, 4, n)
    v["value"] = np.stack(
        (
            o,
            np.maximum(o, c) + rng.integers(0, 4, n),
            np.minimum(o, c) - rng.integers(0, 4, n),
            c,
            rng.integers(1, 60, n),
            1000 + o,
            1000 + c,
        ),
        -1,
    )
    return v


def tiny():
    return {
        **DESIGN,
        "width": 32,
        "layers": 2,
        "heads": 4,
        "ff_width": 64,
        "query_width": 16,
    }


def test_independent_second_window_and_scale():
    v = bars()
    pair = features(np.stack((v[:-1], v[1:])), [1, 1])
    v["value"][0] = v["value"][0] * 7
    after = features(v[None, 1:], [1])
    for k in after:
        np.testing.assert_array_equal(pair[k][1], after[k][0])
    assert (pair["x"][:, 0, [3, 7, 11]] == 0).all()
    assert pair["valid"].sum() == 6142
    v["value"][:, :4] *= 2
    scaled = features(v[None, 1:], [1])
    np.testing.assert_array_equal(scaled["ids"], after["ids"])
    np.testing.assert_array_equal(scaled["x"], after["x"])


def test_full_turn_budget_gradient_identity():
    torch.manual_seed(2)
    logits = torch.randn(2, 511, 6, requires_grad=True)
    lp = F.log_softmax(logits, dim=-1)
    which = torch.arange(511) % 6
    exact = -lp[:, torch.arange(511), which]
    sign = torch.tensor([-1, 0, 1, -1, 0, 1])[which].expand(2, -1)
    logs = torch.stack(
        [torch.logsumexp(lp[:, :, [i, i + 3]], -1) for i in range(3)], -1
    )
    w = age_weights(torch.ones(2, 511, dtype=torch.bool))
    direct = (w * exact).sum(-1)
    equal = turn_budget(exact, w, sign, logs, 0.5)
    tilt = turn_budget(exact, w, sign, logs, 0.6)
    torch.testing.assert_close(equal, direct)
    torch.testing.assert_close(
        torch.autograd.grad(equal.sum(), logits, retain_graph=True)[0],
        torch.autograd.grad(direct.sum(), logits, retain_graph=True)[0],
    )
    assert not torch.allclose(tilt, direct)
    assert w[0, 0].item() == pytest.approx(1 / (5 * 254))


def test_synthetic_complete_graph_and_multi_positive():
    torch.manual_seed(5)
    torch.set_num_threads(2)
    v = bars()
    b = {
        k: torch.from_numpy(a)
        for k, a in features(np.stack((v[:-1], v[1:])), [1, 1]).items()
    }
    net = Learner(tiny())
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    for _ in range(2):
        audit = {}
        loss, parts = mixed_loss(net, b, audit)
        assert parts.shape == (8,) and torch.isfinite(parts).all()
        assert (
            len(audit["weighted_state_gradient_norms"]) == 8
            and min(audit["weighted_state_gradient_norms"]) > 0
        )
        opt.zero_grad()
        loss.backward()
        assert torch.isfinite(net.encoder.embed.weight.grad).all()
        opt.step()
    flat = {k: t.clone() for k, t in b.items()}
    flat["keys"].zero_()
    flat["ids"].zero_()
    z = net.encoder(flat["x"])
    for t in field_losses(net, z, flat):
        assert abs(t.item()) < 2e-5
    flat["valid"][:, :, 4:] = False
    loss, _ = mixed_loss(net, flat)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(net.encoder.embed.weight.grad).all()


def test_causal_attention_and_geometry():
    enc = Encoder(tiny())
    x = torch.randn(2, 32, 32)
    y = x.clone()
    y[:, 23:] += 30

    def hidden(v):
        for block in enc.blocks:
            v = block(v, enc.cos[:32], enc.sin[:32])
        return v

    torch.testing.assert_close(hidden(x)[:, :23], hidden(y)[:, :23])
    a, b, c = torch.randn(3, 2, 6)
    torch.testing.assert_close(compose(compose(a, b), c), compose(a, compose(b, c)))
    torch.testing.assert_close(compose(-a, compose(compose(a, b), c)), compose(b, c))
    assert not torch.allclose(compose(a, b), compose(b, a))


def test_calendar_roll_missing_minute_and_incomplete_bins():
    day = int(np.datetime64("2021-01-05", "D").astype(int))
    starts = np.r_[np.arange(540, 615), np.arange(630, 690), np.arange(810, 900)]
    t = np.concatenate([(day + i) * 1440 + starts for i in range(5)])
    v = bars(len(t))["value"]
    days = np.arange(day, day + 5)
    _, _, _, good, seg, _ = minute_scope(
        t, v, t, days, np.array([0, 0, 0, 1, 1]), "x", False
    )
    assert good.all() and len(np.unique(seg)) == 2
    j = 300
    bad = v.copy()
    bad[j] = [100, 100, 100, 100, 0, 5, 5]
    sc = minute_scope(t, bad, t, days, np.zeros(5), "x", False)
    assert not sc[3][j] and sc[4][j - 1] != sc[4][j + 1]
    mask = np.arange(len(t)) != j
    gap = minute_scope(t[mask], v[mask], t, days, np.zeros(5), "x", False)
    assert gap[4][j] != gap[4][j - 1]
    sc = minute_scope(t, v, t, days, np.zeros(5), "x", False)
    assert sum(len(z) for _, z in aggregate(t, v, sc, 1)) == len(t)
    assert not list(aggregate(t, v, sc, 60))


def test_frozen_quote_interface_and_metrics():
    b = bars(512)
    true = torch.from_numpy(b["value"][:, :4].copy())[None]
    p = quotes(targets(true), true[:, 0, 0])
    torch.testing.assert_close(p, true)
    q = quotes(targets(true), 2 * true[:, 0, 0])
    torch.testing.assert_close(q, p * 2)
    s = metrics(score(true[0].numpy(), true[0].numpy()).sum(0))
    assert (
        s["n"] == 512
        and s["four"] == 512
        and s["other"] + s["peak"] + s["valley"] == 510
    )
    assert s["false_other"] == 0 and s["peak_recall"] == 1 and s["valley_recall"] == 1
    assert QuoteReader()(torch.randn(2, 768)).shape == (2, 512, 4)


def test_microbatch_preserves_logical_update_and_exact_large_quote_keys():
    torch.manual_seed(9)
    v = bars()
    w = bars()
    w["value"][:, :4] += 250000
    w["value"][4, 4:] = np.nan
    pair = features(np.stack([v[:-1], w[:-1], v[1:], w[1:]]), [1, 1, 1, 1])
    b = {k: torch.from_numpy(a) for k, a in pair.items()}
    model = Learner(tiny())
    full, _ = mixed_loss(model, b)
    full.backward()
    grad = model.encoder.embed.weight.grad.clone()
    model.zero_grad()
    vals = []
    for ix in ([0, 2], [1, 3]):
        part, _ = mixed_loss(model, {k: v[ix] for k, v in b.items()})
        (part / 2).backward()
        vals.append(part.detach())
    torch.testing.assert_close(
        torch.stack(vals).mean(), full.detach(), rtol=1e-5, atol=1e-6
    )
    torch.testing.assert_close(
        model.encoder.embed.weight.grad, grad, rtol=8e-4, atol=3e-5
    )


def test_vanishing_full_state_delta_has_bounded_gradient():
    v = bars()
    b = {
        k: torch.from_numpy(x)
        for k, x in features(np.stack([v[:-1], v[1:]]), [1, 1]).items()
    }
    z = torch.zeros(2, 768, requires_grad=True)
    delta, _ = pair_losses(Learner(tiny()), z, b)
    grad = torch.autograd.grad(delta, z)[0]
    assert torch.isfinite(grad).all() and 0 < grad.norm().item() < 10
