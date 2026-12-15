import copy
import numpy as np
import pytest
import torch
from src.reader import Consensus, system, RANGES, rebuild, objectives
from src.frozen import FrozenEncoder, FrozenPrice
from src.fit import create, digest, update, restore, checkpoint, reconstruct, witness
from src.score import stats, contrasts, decide, evaluate
from .toy import data

cpu = torch.device("cpu")
torch.set_num_threads(2)


def test_price_control_receives_all_512_old_candles():
    from src.reader import candle_features, price_patches

    _, base, _ = data(torch.Generator().manual_seed(19), 3)
    u = price_patches(candle_features(base)[1])
    assert u.shape == (len(base), 31, 128)
    step, body, up, down = (4 * u[:, -16:].reshape(len(base), 512, 4).sinh()).unbind(-1)
    c = step.cumsum(1)
    o = c - body
    y = torch.stack((o, torch.maximum(o, c) + up, torch.minimum(o, c) - down, c), -1)
    torch.testing.assert_close(y, base, atol=2e-5, rtol=1e-5)


def test_true_solution_and_constraints():
    a, p = system(False)
    assert a.shape == (31, 16)
    torch.testing.assert_close(p @ a, torch.eye(16), atol=1e-6, rtol=0)
    v, q = system(True)
    assert torch.equal(a, v)
    assert not q[[7, 15]].count_nonzero()
    for m in (p, q):
        b = torch.randn(31)
        resid = a @ (m @ b) - b
        wt = torch.tensor([1 / (j - i) for i, j in RANGES])
        err = a.T @ (wt * resid)
        assert err[m.abs().sum(1) > 0].abs().max() < 1e-5


def test_no_other_price_inputs_or_endpoint_leaks():
    nets, _ = create(42, cpu)
    z, base, y = data(torch.Generator().manual_seed(1), 5)
    for net in nets.values():
        torch.nn.init.normal_(net.vote[-1].weight, std=0.04)
    nets["price"].eval()
    y0 = nets["price"](z, base)[0]
    torch.testing.assert_close(
        y0, nets["price"](torch.full_like(z, float("nan")), base)[0], rtol=0, atol=0
    )
    free = nets["free"].eval()
    a, v, e = free(z, base)
    pinned, v2, e2 = free(z, base, pin_at_inference=True)
    torch.testing.assert_close(v, v2)
    torch.testing.assert_close(
        base[:, [255, 511], 3], pinned[:, [255, 511], 3], rtol=0, atol=0
    )
    assert e[:, [7, 15]].abs().mean() > 0 and not e2[:, [7, 15]].count_nonzero()
    assert not torch.equal(a, pinned)
    g = torch.autograd.grad(a[:, 511, 3].sum(), v)[0]
    assert g[:, -16:].abs().sum() > 0


def test_ohlc_gap_wicks_and_motion():
    z, b, t = data(torch.Generator().manual_seed(2), 4)
    ends = torch.randn(len(z), 16)
    y = rebuild(b, ends, torch.randn_like(b[:, :, 0]))
    torch.testing.assert_close(y[:, 0, 0], b[:, 0, 0])
    torch.testing.assert_close(y[:, 31::32, 3], b[:, 31::32, 3] + ends)

    def fields(x):
        o, h, low, c = x.unbind(-1)
        assert (h >= torch.maximum(o, c)).all() and (low <= torch.minimum(o, c)).all()
        return [
            o[:, 1:] - c[:, :-1],
            h - torch.maximum(o, c),
            torch.minimum(o, c) - low,
        ]

    for a, d in zip(fields(y), fields(b)):
        torch.testing.assert_close(a, d)
    a, _ = system(False)
    vote = ends @ a.T
    losses = objectives((y, vote, ends), b, y)
    assert losses.max() < 1e-10
    flat = torch.zeros_like(b)
    assert not objectives(
        (flat, torch.zeros_like(vote), ends), flat, flat
    ).count_nonzero()


def test_gradient_and_resume_match_for_both_seeds():
    teacher = (
        FrozenEncoder().requires_grad_(False).eval(),
        FrozenPrice().requires_grad_(False).eval(),
    )
    original = [digest(q) for q in teacher]
    for seed in (42, 43):
        nets, opts = create(seed, cpu)
        z, x, _ = data(torch.Generator().manual_seed(seed), 1)
        x = x.double()
        assert len({digest(v) for v in nets.values()}) == 1
        row = update(teacher, nets, opts, x, 1, True)
        state = copy.deepcopy(checkpoint(nets, opts, seed, {"mock": True}, 1, [row]))
        first = update(teacher, nets, opts, x, 2, True)
        heads, optim = restore(state, {"mock": True}, cpu, seed)
        replay = update(teacher, heads, optim, x, 2, True)
        assert first == replay
        assert [digest(h) for h in heads.values()] == [digest(h) for h in nets.values()]
        assert original == [digest(q) for q in teacher]
        with pytest.raises(ValueError):
            restore(state, {"mock": False}, cpu, seed)
        outputs = witness(teacher, heads, x)
        y = reconstruct(heads["free"], teacher[1], outputs[0], [1.0, 2.0])
        torch.testing.assert_close(
            y / torch.tensor([1.0, 2.0])[:, None, None],
            torch.exp(outputs[-1].double() / 1e4),
        )
        assert not any(t.grad is not None for h in teacher for t in h.parameters())


def test_identical_price_case_and_nonfinite():
    net = Consensus("free")
    y = torch.zeros(2, 512, 4)
    with pytest.raises(ValueError):
        net(y, y)
    x = np.ones((9, 512, 4))
    report, e = stats(x, x)
    assert report["primary"]["quiet"] == 0 and report["primary"]["joint"] is None
    assert not contrasts(e, e, np.zeros(9))["supported"]
    with pytest.raises(ValueError):
        stats(x, np.full_like(x, np.nan))


def test_paired_selection_and_old_anchor_alarm():
    _, truth, _ = data(torch.Generator().manual_seed(2), 12)
    t = np.exp(truth.double().numpy() * 1e-4)
    bad = t.copy()
    bad[:, 1:] *= 1.003
    f = dict(
        truth=t,
        blocks=np.arange(len(t)),
        old=bad,
        price=bad,
        locked=bad,
        repinned=bad,
        free=t,
        shuffle=bad,
        dct=bad,
    )
    report = evaluate(f)
    both = {str(s): {"1": report} for s in (42, 43)}
    d = decide(both)
    assert (
        d["both"]["useful_repair"]
        and d["both"]["extra_embedding_value"]
        and d["both"]["endpoint_value"]
    )
    broken = copy.deepcopy(both)
    broken["43"]["1"]["metrics"]["free"]["primary"]["quiet"] = 0.16
    assert decide(broken)["conclusion"] == "not_passed"
    f["locked"] = t
    with pytest.raises(ValueError, match="Endpoint constraint"):
        evaluate(f)


def test_ordered_interval_truth_alignment():
    z, base, t = data(torch.Generator().manual_seed(11), 2)
    delta = t[:, 31::32, 3] - base[:, 31::32, 3]
    u = delta @ system(False)[0].T
    assert objectives((t, u, delta), base, t)[1] < 1e-10
    assert objectives((t, u.flip(1), delta), base, t)[1] > 1e-3
