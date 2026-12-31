"""Unit checks use disjoint synthetic fixtures and never score the study streams."""

import torch
import evaluate
from network import Screen, ARMS, fold
from objective import tasks, combined, audit
from paths import batch
from conflict import collisions
from trial import setting

torch.set_num_threads(1)


def case():
    torch.manual_seed(710)
    return Screen(), batch(8, 82000)[0]


def live(net):
    for layer in [*net.down, *net.up]:
        torch.nn.init.normal_(layer.weight, std=0.1)


def test_solo_record_and_initial_equality():
    net, x = case()
    expected = net(x, "D")
    for arm in ARMS:
        a, b, z = net(x, arm)
        for v, u in zip((a, b), expected[:2], strict=True):
            assert all(torch.equal(i, j) for i, j in zip(v, u, strict=True))
        assert torch.equal(z, expected[2])
    z = expected[2]
    assert z.shape == (16, 253)
    valid = torch.ones((16, 32), dtype=torch.bool)
    torch.testing.assert_close(
        net.decode(z, net.joint.matrices(), valid), expected[0][-1], rtol=0, atol=0
    )
    live(net)
    for a, b in zip(
        net.read(z[:1].detach().clone(), net.joint.matrices(), "B"),
        net.read(z, net.joint.matrices(), "B"),
        strict=True,
    ):
        torch.testing.assert_close(a[-1], b[-1][:1], rtol=1e-4, atol=1e-5)


def test_inverse():
    net, _ = case()
    net.double()
    live(net)
    x, y = (
        torch.randn(3, 32, 32, dtype=torch.double),
        torch.randn(3, 16, 32, dtype=torch.double),
    )
    u, v, *_ = net.loop(x, y, "B")
    assert (u - x).abs().max() > 0 and (v - y).abs().max() > 0
    a, b = net.inverse_loop(u, v)
    torch.testing.assert_close(x, a, rtol=0, atol=1e-12)
    torch.testing.assert_close(y, b, rtol=0, atol=1e-12)


def test_gradient_directions():
    net, x = case()
    live(net)
    for arm in ("J", "C", "U", "V", "B"):
        a, b, _ = net(x, arm)
        assert bool(
            torch.autograd.grad(
                a[-1].square().sum(),
                net.segment.weight,
                retain_graph=True,
                allow_unused=True,
            )[0]
            is not None
        ) == (arm in "VB")
        assert bool(
            torch.autograd.grad(
                b[-1].square().sum(), net.price.weight, allow_unused=True
            )[0]
            is not None
        ) == (arm in "UB")


def test_interventions():
    net, x = case()
    live(net)
    c = net(x, "D")[2]
    mats = net.joint.matrices()
    for arm, fix in [("U", "no_down"), ("V", "no_up"), ("B", None)]:
        a, b = net.read(c, mats, arm)
        if fix:
            for left, right in zip((a, b), net.read(c, mats, arm, fix), strict=True):
                assert torch.equal(left[-1], right[-1])
        else:
            for k, other in [("no_up", "V"), ("no_down", "U")]:
                for left, right in zip(
                    net.read(c, mats, other), net.read(c, mats, arm, k), strict=True
                ):
                    assert torch.equal(left[-1], right[-1])


def test_active_parameters_and_budget():
    net, x = case()
    groups = net.groups()
    assert (
        len(set(net.parameters())) == len(sum(groups, [])) == len(set(sum(groups, [])))
    )
    used = {}
    for arm in ARMS:
        net.zero_grad(set_to_none=True)
        w = setting(dict(weights=[1.0, 0.1, 0.1]), arm)
        combined(tasks(net, x, arm), w).backward()
        used[arm] = [k for k, p in net.named_parameters() if p.grad is not None]
        assert all(
            torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None
        )
    assert used["D"] == used["E"] == used["R"]
    assert used["C"] == used["U"] == used["V"] == used["B"]
    assert set(used["D"]) < set(used["J"]) < set(used["C"])
    assert min(audit(net, x, "J")["norms"]) > 0


def test_simultaneous_order_collision():
    x = collisions(9, 80122)
    coarse = fold(x)
    assert torch.equal(
        coarse.reshape(9, 9, 16, 4)[:, 0], coarse.reshape(9, 9, 16, 4)[:, 7]
    )
    assert evaluate.label_match(x, evaluate.directions) == 1
    assert abs(evaluate.label_match(coarse, evaluate.directions) - 1 / 3) < 1e-10
    # Move only queries. Rolling keys and queries together would preserve the answer.
    bad = x.view(9, 3, 3, 32, 4).clone()
    bad[:, 1:] = bad[:, 1:].roll(1, 2)
    assert evaluate.label_match(bad.reshape_as(x), evaluate.directions) == 0
    code = evaluate.pairs(evaluate.exact_order(bad.reshape_as(x)))
    assert evaluate.score(code)["avg"] == 0
    assert abs(evaluate.score(coarse.flatten(1))["avg"] - 1 / 3) < 1e-10


def test_synthetic_scoring(monkeypatch):
    net, _ = case()
    live(net)
    from quiz import episodes

    monkeypatch.setattr(
        evaluate, "episodes", lambda n, seed, fn: episodes(58, seed + 100000, fn)
    )
    monkeypatch.setattr(
        evaluate, "collisions", lambda n, seed: collisions(15, seed + 100000)
    )
    monkeypatch.setattr(evaluate, "batch", lambda n, seed: batch(24, seed + 100000))
    for arm in ("D", "B"):
        e = evaluate.evaluate(net, arm, True)
        assert e["solo_error"] < 1e-4 and e["new"]["truth_rule"] == 1
        assert len(e["repair"]["normal"]["price_by"]) == 24


def test_decision_with_identical_arms(monkeypatch):
    import decision
    from quiz import episodes

    monkeypatch.setattr(
        evaluate, "episodes", lambda n, seed, fn: episodes(58, seed + 150000, fn)
    )
    monkeypatch.setattr(
        evaluate, "collisions", lambda n, seed: collisions(17, seed + 150000)
    )
    monkeypatch.setattr(evaluate, "batch", lambda n, seed: batch(24, seed + 150000))
    monkeypatch.setattr(decision, "sha", lambda path: "stub")
    net, _ = case()
    sample = evaluate.evaluate(net, "B", True)
    r = {
        k: dict(
            seed=70,
            arm=k,
            release="stub",
            start=sample,
            initial=0,
            active=1,
            data=0,
            weights=[1, 2, 3],
            params=3,
            calibration_sha=0,
            trace={str(j): dict(metrics=sample) for j in range(128, 2049, 128)},
        )
        for k in ARMS
    }
    result = decision.assess(r, 70)
    assert (
        not result["passed"]
        and not result["correction_pass"]
        and not result["structure_pass"]
    )
