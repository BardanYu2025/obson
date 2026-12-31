import torch
import torch.nn.functional as F
from paths import batch, targets
from network import fold, Screen, CUTS, update
from model import CONTENT
from trial import ARMS
from refine import split, legal
from objective import tasks, change, select_delta
from quiz import episodes, retrieval, pairs, order, level


def sample():
    torch.manual_seed(490)
    return Screen(), batch(16, 99323)


def test_baseline_and_pair():
    net, (x, d, t) = sample()
    m = net.joint.matrices()
    old = net.joint.pack(net.hidden(x, torch.ones_like(x[..., 0], dtype=torch.bool)), m)
    for multi in (False, True):
        got, _ = net.write(x, m, multi)
        assert torch.equal(old, got)
    assert torch.equal(net(x, "MP1")[0], net(x, "SP0")[0])
    assert torch.equal(net(x, "MD0")[0], net(x, "SD0")[0])
    assert torch.equal(fold(fold(x))[:16], fold(fold(x))[16:])
    assert torch.equal((x[16:] != x[:16]).sum((1, 2)), torch.full_like(t, 2))
    assert select_delta(d, t).abs().min() > 0
    assert (fold(x)[16:][t % 2 == 1] == fold(x)[:16][t % 2 == 1]).all()


def test_detail_protection():
    torch.manual_seed(601)
    y = torch.randn(8, 32, 32, dtype=torch.double)
    coarse = torch.randn(8, 8, 32, dtype=torch.double)
    modified = update(y, coarse, torch.randn(32, dtype=y.dtype))

    def delta(p):
        return p.view(8, 8, 4, 32).diff(dim=2)

    torch.testing.assert_close(delta(y), delta(modified), rtol=0, atol=1e-14)


def test_actual_hierarchy():
    net, (x, _, _) = sample()
    net.gates.data.fill_(0.27)
    mat = net.joint.matrices()
    s, _ = net.write(x, mat, True)
    q, p = net.pieces(s)
    torch.testing.assert_close(p.sum(1), F.normalize(s, dim=-1))
    torch.testing.assert_close(
        q @ q.T, F.normalize(s, dim=-1) @ F.normalize(s, dim=-1).T
    )
    assert CUTS == (0, 63, 126, 253)
    pred, r, _, observed = net.read(s, mat, True)
    assert legal(pred).all()
    assert torch.equal(fold(fold(pred)), observed[0])
    assert torch.equal(fold(pred), observed[1])
    torch.testing.assert_close(
        net.read(s[:1], mat, True)[0], pred[:1], rtol=2e-5, atol=2e-5
    )
    for k in ("all", "mute", "far"):
        for see in (False, True):
            a, raw, _, saved = net.read(s, mat, see)
            b, d, _, states = net.read(s, mat, see, k)
            assert torch.equal(a, b) and all(
                torch.equal(v, w) for v, w in zip(saved, states)
            )
            assert (not torch.equal(raw[-1][:, 8:], d[-1][:, 8:])) == see
    for h in net.spectrum():
        assert h["rank"] == h["rows"]
    # Adding a component in a later direction and preserving norm leaves the root unchanged.
    from network import reflect

    rows = F.normalize(net.basis, dim=-1).unbind()
    v = q.clone()
    v[:, 126:] *= -1
    changed = reflect(v, rows[::-1])
    _, rr, _, _ = net.read(changed, mat, True)
    torch.testing.assert_close(r[0], rr[0], atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(r[1], rr[1], atol=2e-6, rtol=2e-5)
    assert not torch.allclose(r[2], rr[2])


def test_oracle():
    _, (x, d, t) = sample()
    parent = d[0]
    for u in d[1:]:
        parent = torch.stack(split(parent, u), 2).flatten(1, 2)
    torch.testing.assert_close(parent, x)
    a, b, c = change(torch.zeros(len(x), CONTENT), d, targets(x), t)
    assert a.sum() == 0 and torch.equal(b, c)


def test_transfer():
    for rule in (order, level):
        q = episodes(24, 45000, rule)
        assert retrieval(pairs(rule(q.reshape(-1, 4, 8, 4))))["avg"] == 1
        assert q.flatten(1).unique(dim=0).size(0) == len(q)


def test_task_gradients():
    net, b = sample()
    assert len(ARMS) == 14
    for arm in ARMS:
        net.zero_grad(set_to_none=True)
        terms = tasks(net, b, arm)
        assert len(terms) == (1 if arm[1] in "DU" else 4)
        sum(terms if arm[-1] == "1" else terms[:2]).backward()
        assert all(
            torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None
        )
        assert (net.gates.grad.norm() > 0).item() == (arm[0] == "M")
        if len(terms) > 1:
            assert (net.context.weight.grad.norm() > 0).item() == (arm[1] in "PF")


def test_fixed_probes(monkeypatch):
    import evaluate
    from quiz import episodes as make
    from paths import batch as draw

    # Exercise the reporting path without seeing either locked evaluation split.
    monkeypatch.setattr(
        evaluate, "episodes", lambda n, seed, rule: make(60, seed + 90000, rule)
    )
    monkeypatch.setattr(evaluate, "batch", lambda n, seed: draw(n, seed + 90000))
    net, _ = sample()
    for arm in ("SU0", "SF0", "MN1", "MP1"):
        d = evaluate.evaluate(net, arm, True)
        assert d["order"]["answer"]["avg"] == 1.0
        if arm[1] == "U":
            continue
        assert d["inheritance"] == 0 and d["repeat_error"] < 1e-4
        if arm[1] == "N":
            assert d["tail_abs"]["far"] == d["tail_abs"]["none"]
