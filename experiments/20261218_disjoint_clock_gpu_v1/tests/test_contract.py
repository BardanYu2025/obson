"""Independent arithmetic witnesses. Only synthetic histories."""

import numpy as np
import pytest
import torch
from src.core import (
    LENGTHS,
    TRACE,
    Memory,
    N,
    bounded,
    contexts,
    effective,
    prepare,
    quadratic,
    visible,
)
from src.delivery import checkpoint, resume
from src.order import compare, halves, order_scores
from src.questions import PHASE, TURN, event
from src.readout import (
    coefficients,
    direct,
    encode,
    indices,
    price_error,
    rolling,
    structure,
)
from src.scoring import turn_report
from src.statistics import intervals
from src.train import ARMS, Trial, fingerprint
from torch.nn import functional as F

torch.set_num_threads(2)
CPU = torch.device("cpu")


def batch(seed):
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(2, 8, 513, 4)).astype("f4")
    raw[..., 2:] = np.abs(raw[..., 2:])
    old = raw[0, :, :512].copy()
    new = raw[0, :, 1:].copy()
    peer = raw[1, :, 1:].copy()
    for x in (old, new, peer):
        x[:, 0, 0] = 0
    show = rng.integers(2, size=(8, 64, 1)) == np.arange(8) // 4
    m = (rng.integers(2, size=(256, 1)) == np.arange(2)).reshape(512)
    return old, new, peer, show.reshape(8, 512), np.tile(m, (8, 1))


def test_all_terms_and_views():
    torch.manual_seed(703)
    net = Memory()
    old, now, peer, show, left = [torch.from_numpy(x) for x in batch(51)]
    shared = prepare((old, now, peer, show, left))
    z = net.write_state(shared[0])
    _prev, cur, b, blind, a0, a1, b0, b1 = z.chunk(8)

    def contrast(x, y):
        u, v = [F.normalize(s[:, 520:], dim=1) for s in (x, y)]
        a = u @ v.T / 0.16
        return (
            -(a.log_softmax(1).diagonal().mean() + a.log_softmax(0).diagonal().mean())
            / 2
        )

    expected = {
        "prior": (cur, blind, b),
        "aligned": (a0, a0, b0),
        "disjoint": (a0, a1, b1),
        "stop": (a0, a1, b1),
    }
    ref = net.objective(shared, "prior")
    for k in ARMS:
        p, q, r = expected[k]
        terms = net.objective(shared, k)
        torch.testing.assert_close(
            terms[[3, 6]], torch.stack([contrast(p, q), contrast(p, r)])
        )
        assert torch.equal(terms[[0, 1, 2, 4, 5, 7]], ref[[0, 1, 2, 4, 5, 7]])
        (grad,) = torch.autograd.grad(effective(terms, k).sum(), terms)
        assert torch.equal(
            grad, torch.tensor([1, 1, 1, k != "stop", 1, 1, k != "stop", 1])
        )
        (grad_probe,) = torch.autograd.grad(terms[7], net.stem.weight)
        assert not grad_probe.count_nonzero()
    assert abs(float(ref[3].detach()) - float(ref[6].detach())) > 1e-5
    # A complete state, including the price column, must be read from bytes.
    z = encode(net, now.numpy())
    assert z.nbytes == 2048 * len(now)
    q, w, bias = coefficients(net)
    modes = structure(z, q)
    z2 = z.copy()
    z2[:, :512] += 100
    assert np.array_equal(modes, structure(z2, q))
    out = direct(z, modes, w, bias)
    np.testing.assert_allclose(
        out, net.read(torch.tensor(z).float())[0].detach().numpy(), rtol=1e-5, atol=2e-6
    )


def test_gap_mask_and_same_absolute_time():
    old, now, _, _, left = [torch.from_numpy(x) for x in batch(177)]
    assert torch.equal(visible(now, left) * visible(now, ~left), torch.zeros(8, N, 5))
    changed = now.clone()
    changed[~left] = 1e3
    changed[:, 1:, 0] += 100 * (~left[:, :-1])
    assert torch.equal(visible(now, left), visible(changed, left))
    all_visible = torch.ones_like(left)
    p, q = [contexts(visible(x, all_visible)) for x in (old, now)]
    assert torch.equal(p[:, 33:481], q[:, 32:480])


def test_original_anchor_and_bounded_curvature():
    a = torch.randn(3, 512, requires_grad=True)
    terms = [a.unfold(1, k, 1).mean(2).square().sum() for k in LENGTHS]
    truth = (a.square().sum() + sum(terms) / len(terms)) / (2 * a.numel() * TRACE)
    h = quadratic()
    pred = bounded(a, h)
    torch.testing.assert_close(truth, pred)
    torch.testing.assert_close(
        torch.autograd.grad(pred, a)[0],
        torch.autograd.grad(truth, a)[0],
        atol=1e-8,
        rtol=3e-5,
    )
    eigen = torch.linalg.eigvalsh(h.double())
    assert 0.90 < eigen.min() and eigen.max() < 1.67
    x = np.random.default_rng(473).normal(size=(3, 512, 4))
    x[:, 0, 0] = 0
    x[..., 2:] = abs(x[..., 2:])
    y = np.concatenate(
        [x[:, :, :2].sum(-1, keepdims=True), x[:, :, :1], x[:, :, 2:]], -1
    )
    assert not price_error(y, x, np.ones(3)).any()


@pytest.mark.parametrize("seed", [42, 43])
def test_formal_size_checkpoint_continues_four(seed, tmp_path):
    t = Trial(seed, CPU)
    assert sum(w.numel() for w in t.models["prior"].parameters()) == 2373
    assert {fingerprint(m) for m in t.models.values()} == {t.init}
    t.advance(batch(seed))
    info = t.audit[0]["arms"]
    for a in ARMS:
        assert info[a]["active_weights"][3] == np.float32(0 if a == "stop" else 0.18)
        assert info[a]["active_weights"][6] == np.float32(0 if a == "stop" else 0.12)
        assert info[a]["residual"] < 5e-4
    assert all(
        torch.equal(t.models["stop"].probe.state_dict()[k], v)
        for k, v in t.models["disjoint"].probe.state_dict().items()
    )
    assert not torch.equal(
        t.models["stop"].stem.weight, t.models["disjoint"].stem.weight
    )
    checkpoint(t, tmp_path, "scope")
    cold = Trial(seed, CPU)
    resume(cold, tmp_path, "scope")
    t.advance(batch(seed + 17))
    cold.advance(batch(seed + 17))
    assert t.stream == cold.stream and t.trace == cold.trace
    for arm in ARMS:
        assert fingerprint(cold.models[arm]) == fingerprint(t.models[arm])


def test_order_equation_tie_and_wrongday():
    rng = np.random.default_rng(143)
    a, b = rng.normal(size=(2, 6, 512, 8))
    for i in (0, 1, None):
        j = 1 - i if i is not None else None
        x, y = halves(a, i), halves(b, j)
        # Compare the two possible matchings by their squared distances.
        distance = lambda z, x=x: ((x - z) ** 2).sum(2).reshape(6, 8, 2).sum(2)
        assert np.all(
            compare(x, y) == (distance(y) < distance(y[:, np.arange(16) ^ 1]))
        )
        assert np.all(compare(x, x) == 1)
        assert np.all(compare(x, -x) == 0)
        assert np.all(compare(x, np.zeros_like(x)) == 0.5)
    rows = np.zeros((6, 4), dtype=int)
    rows[:, 3] = np.arange(6)
    p = {k: rows for k in ("opposite", "turn", "single", "pairs")}
    p["offday"] = np.array([1, 0, 3, 2, -1, -1])
    cube = np.tile(np.arange(16)[None, :, None], (6, 1, 1)).astype(float)
    cube[1::2] *= -1
    views = {(s, k): cube for s in [0, 1] for k in range(3)}
    o, raw = order_scores(views, p)
    assert o["local"]["score"] == o["local"]["on_support"] == 1
    assert o["local"]["supported"] == 4 and o["local"]["wrong_date"] == 0
    assert raw["local"].shape == (6, 2, 8)


def test_abs_time_events_and_error_denominators():
    x = np.zeros((2, 575, 4))
    x[:, :, 0] = np.arange(575)
    x[:, TURN, 1] = 1
    x[:, TURN + 1, 1] = -1
    win = rolling(x)
    assert not win[:, 0, 0].any()
    uv = indices(win[:, :, 1], np.tile(PHASE, (2, 1))).reshape(2, 64, 7, 2)
    assert (event(uv) == 1).all()
    y = np.tile([0, 0, 0, 1, -1, 1, -1], (2, 1))
    truth = dict(
        turn=y, kind=np.tile([0, 1, 2, 3, 3, 3, 3], (2, 1)), small=y != 0, jump=y == 0
    )
    rows = np.zeros((2, 4), int)
    rows[1, 3] = 1
    p = {"swap": np.array([1, 0]), "turn": rows}
    uv[:, :, 1] = 0
    uv[:, :, 5] = 0
    d = turn_report(uv, truth, p, np.arange(2))
    assert d["false"]["n"] == 2 * 64 * 3
    assert d["false"]["score"] == 2 / 3
    assert d["reversed"]["score"] == 0.5 and d["missed"]["score"] == 0.25
    assert d["wrong_twice"]["score"] == 0.75
    assert (
        d["flat"]["score"] == 1
        and d["one_flat"]["score"] == 0
        and d["same_sign"]["score"] == 1
    )
    assert d["false"]["score"] != d["nonzero_incorrect"] / d["false"]["n"]


def test_no_information_no_claim():
    gap = intervals({"constant": (0.2, np.zeros(27))}, np.arange(27))
    assert not gap["simultaneous"]["constant"]["informative"]


def test_gate_cannot_trade_false_turns_for_order(monkeypatch):
    from src import scoring
    from src.identity import CFG

    def item():
        return dict(score=0.5, influence=np.zeros(27), on_support=0.6, wrong_date=0.4)

    def model():
        return dict(
            order={"local": item(), "full": item()},
            direct={
                "turn": dict(**item(), false=item()),
                "opposed": item(),
                "pair": dict(**item(), wrong=item()),
                "far": item(),
                "profile": item(),
            },
            replace={"turn": {"false": item()}},
            structure={"far": item(), "profile": item()},
        )

    reports = {str(s): {k: model() for k in (*ARMS, "zero")} for s in CFG["seeds"]}
    fixed = {
        "mix": model()["direct"],
        "half": model()["direct"],
        "order": {
            k: model()["order"] for k in ("range", "absbody", "body", "log1p_range_bp")
        },
    }
    rows = np.zeros((27, 4), int)
    rows[:, 3] = np.arange(27)
    p = {k: rows for k in ("single", "turn", "pairs", "opposite")}
    plan = {
        "new_support": {"clock": {"eligible": True}},
        "mandate": {"promotion_allowed": False, "final_opened": False},
    }

    def mock(gaps, days):
        assert len(gaps) == 82 and len(days) == 27
        tb = {
            k: dict(lo=0.035, hi=0.045, half_width=0.005, gap=0.04, informative=True)
            for k in gaps
        }
        for s in CFG["seeds"]:
            tb[f"{s}_false"].update(lo=-0.01, hi=0.01, half_width=0.01, gap=0.0)
        tb["42_opposed_mix"]["half_width"] = 0.03
        tb["43_opposed_mix"]["informative"] = False
        tb["43_false"]["hi"] = 0.02
        tb["42_full_prior"]["gap"] = 0.02999
        return dict(simultaneous=tb)

    monkeypatch.setattr(scoring, "intervals", mock)
    rec = scoring.decide(reports, fixed, p, plan)
    assert rec["conclusions"]["intervention"] and not rec["conclusions"]["safeguards"]
    assert (
        not rec["conclusions"]["full_window"]
        and not rec["conclusions"]["all_exploratory_checks"]
    )
    assert not rec["promotion_allowed"] and not rec["final_opened"]
    assert rec["indeterminate_contrasts"] == {
        "42_opposed_mix": "wide",
        "43_opposed_mix": "zero_variance",
    }
    assert rec["checks"]["42"]["protected"] and not rec["checks"]["43"]["protected"]


def test_hidden_patterns_and_state_isolation():
    _, x, _, _, _ = batch(101)
    m = Memory()
    for parity in (0, 1):
        v = x.copy()
        v[:, 1 - parity :: 2] = 1000
        # Alternating masks leave no visible gaps.
        v[..., 0] = -123
        np.testing.assert_array_equal(encode(m, v, parity), encode(m, x, parity))


def test_fixed_reference_half_width_and_raw_distances():
    # Same two-bar endpoint protects the mathematical interpretation of the cost.
    e = torch.zeros(511, N)
    idx = torch.arange(511)
    e[idx, idx] = 0.5
    e[idx, idx + 1] = -0.5
    h = quadratic()
    scores = ((e @ h) * e).sum(1)
    assert scores.max() / scores.min() < 1.02
    y = torch.ones(1, N) / 32
    y[:, 256:] *= -1
    assert 1.64 < float(bounded(y, h) / bounded(e[94:95], h)) < 1.65
