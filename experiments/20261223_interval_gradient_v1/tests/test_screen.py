import pytest
import torch
from src.net import dual
from src.series import N, special, batch, deltas, probes, order
from src.audit import start, weights, optimizers, losses, grads
from src.metrics import turns, details, solve, saved, answer
from src.identity import CFG


def test_held():
    for hold in (True, False):
        t, sides, i, j = special(34123, 128, hold, True)
        assert ((i % 2 != j % 2) == hold).all()
        assert (t[:, 0, 0] == 0).all()
        assert (t[:, :, 1] >= t[:, :, [0, 3]].amax(-1)).all()
        assert (t[:, :, 2] <= t[:, :, [0, 3]].amin(-1)).all()
        assert (
            deltas(t, N).view(128, 8, 2)[torch.arange(128), :, sides]
            == torch.tensor([0, 0, 2, 0] * 2)
        ).all()
        assert torch.equal(
            t.view(128, 8, N, 4)[:, :4],
            special(34123, 128, hold, True)[0].view(128, 8, N, 4)[:, :4],
        )


def test_half():
    t = batch(811, 40)
    assert not set(CFG["spans"]) & set(CFG["unseen"])
    for a in CFG["spans"] + CFG["unseen"]:
        d = deltas(t, a)
        for i in range(d.shape[1]):
            start = i * a // 2
            full = t[:, start : start + a]
            recent = full[:, a // 2 :]
            assert torch.equal(
                d[:, i, 0], full[:, :, 1].amax(1) - recent[:, :, 1].amax(1)
            )
            assert torch.equal(
                d[:, i, 1], recent[:, :, 2].amin(1) - full[:, :, 2].amin(1)
            )
    assert probes(t).shape == (len(t), 60)


@pytest.mark.parametrize("send", [True, False])
def test_gradient_isolation(send):
    x = batch(877, 1)
    m = start(812)
    a, b = losses(m, x, weights(), send)
    assert torch.isfinite(a) and torch.isfinite(b)
    b.backward()
    assert all(p.grad is not None for p in m.questions.parameters())
    assert all((p.grad is not None) == send for p in m.encoder())
    assert all(p.grad is None for p in m.dec.parameters())
    used = [
        id(p)
        for opt in optimizers(m)
        for group in opt.param_groups
        for p in group["params"]
    ]
    assert sorted(used) == sorted(map(id, m.parameters()))


def test_gradient_no_change_to_head():
    x = batch(877, 2)
    m = start(817)
    a, b = losses(m, x, weights(), True)
    c, d = losses(m, x, weights(), False)
    assert a == c and b == d
    assert grads(m, a, b)["aux"] > 0
    pars = list(m.questions.parameters())
    assert all(
        torch.equal(q, r)
        for q, r in zip(torch.autograd.grad(b, pars), torch.autograd.grad(d, pars))
    )


def test_independent():
    x = batch(812, 2)
    m = start(812)
    z = saved(m, x)
    assert z.shape == (len(x), 4096) and not z.requires_grad
    expected = m(x, True)[0].detach()
    x.zero_()
    assert torch.equal(expected, answer(m, z))
    with pytest.raises(ValueError):
        m.decode(z[:, 2:])
    torch.testing.assert_close(answer(m, z.flip(0)), expected.flip(0))
    assert torch.equal(m.encode(x), m.encode(x)[:1].expand_as(z))


def test_dual():
    # Compare the vectorized update with a single-head direct difference of norms.
    x = torch.randn(3, 7, 24, dtype=torch.double)
    y = x.view(3, 7, 3, 8)
    y = y / (1 + y.square().mean(-1, keepdim=True)).sqrt()
    q, k = y[:, -1:], y[:, :-1]
    u = (1 + (q + k).square().sum(-1, keepdim=True)).sqrt()
    v = (1 + (q - k).square().sum(-1, keepdim=True)).sqrt()
    s = torch.cat([(u - v) / 2, torch.zeros_like(u[:, :1])], 1)
    r = (s - s.mean(1, keepdim=True)).tanh()
    r = (r - r.mean(1, keepdim=True))[:, :-1]
    a, b = (q + k) / u, (q - k) / v
    d = torch.cat([r * (a + b), (r * (a - b)).mean(1, keepdim=True)], 1)
    torch.testing.assert_close(dual(x, 3), x + d.flatten(2) / 8)


def test_readouts():
    x = batch(822, 2)
    scores = details(x, x)
    assert (
        scores["mae"] == scores["false_turn"] == scores["tie_break"] == 0
        and scores["recall"] == 1
    )
    assert turns(torch.tensor([[0, 1, 2, 1, 0, 2, 2]])).tolist() == [[0, 1, 0, -1, 0]]
    y = torch.tensor([[[0, 2, 0, 1], [1, 1, -1, 0]], [[0, 2, -1, 0], [0, 2, -1, 0]]])
    s, m = order(y)
    assert s[0] == 1 and m.tolist() == [True, False]
    t = x.flatten(1)
    torch.testing.assert_close(solve(t, t, t), solve(t * 2, t * 2, t))


def test_output_gate():
    from src.audit import gates

    p = dict(
        price={
            k: 0.1
            for k in [
                "mae",
                "far",
                "near",
                "p95",
                "recall",
                "false_turn",
                "tie_break",
                "strict_tie_break",
            ]
        },
        wicks={
            k: dict(response_error=0.1, outside_peak=0.1) for k in ["upper", "lower"]
        },
        transfer=dict(nmse=[1.0, 1.0], order=0.5),
        taught_nmse=0.2,
        corners={
            k: dict(mae=0.1, mixed_error=0.1, nuisance=0.1) for k in ["high", "low"]
        },
    )
    ref = dict(raw=p["transfer"])
    b = dict(p, transfer=dict(nmse=[0.8, 0.8], order=0.6))
    assert all(gates(p, b, ref).values())
    b["price"] = dict(p["price"], far=0.12)
    assert not gates(p, b, ref)["far"]
    assert not gates(p, p, ref)["order"]
