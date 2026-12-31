import numpy as np
import torch
import torch.nn.functional as F
from objective import grid, relation, reflect, twins, terms
from refine import legal
from trial import mix, Screen
from evaluate import mixed_questions, two_scores, shared_test, two_questions
from market import chronology, survey
from quiz import pairs, CLASSES

torch.set_num_threads(1)


def test_views():
    for seed in range(4):
        z = twins(500000 + seed).reshape(2, 2, 8, 32, 4)
        assert legal(z).all()
        assert torch.equal(z[:, 1], reflect(z[:, 0]))
        assert not (z[0, :, None] == z[1, :, :, None]).all(-1).all(-1).any()
        assert not (z[0, 0] == z[1, 0]).all(-1).any()
        assert torch.equal(reflect(reflect(z)), z)


def test_sign_identity():
    x = torch.randn(2, 2, 8, 13, dtype=torch.double)
    a, b = F.normalize(x, dim=-1).unbind()
    sim = grid(x.flatten(0, 2))
    torch.testing.assert_close(sim.mean((0, 1)), a.mean(0) @ b.mean(0).T)
    v = CLASSES.double()
    torch.testing.assert_close((v @ v.T).square(), 4 + 2 * (pairs(v) @ pairs(v).T))


def test_contrast():
    e = torch.eye(8)
    d = torch.stack([e, -e, e, -e]).flatten(0, 1)
    f = torch.stack([e, e, e, e]).flatten(0, 1)
    assert relation(d, "B") > relation(d, "S") + 1
    assert relation(f, "U") > relation(f, "B") + 1
    torch.testing.assert_close(relation(d, "J"), relation(f, "B"))


def test_no_guide():
    net = Screen()
    x = mix(33034)
    y, c = net(x)
    assert c.shape == (64, 253)
    torch.testing.assert_close(
        net.readback(c[:1], net.joint.matrices()), y[:1], rtol=1e-4, atol=1e-5
    )
    torch.testing.assert_close(c[:1], net(x[:1])[1], rtol=1e-4, atol=1e-5)
    terms(net, x, "B")[1].backward()
    e, d = net.groups()
    assert any(p.grad is not None and p.grad.norm() > 0 for p in e)
    assert all(p.grad is None for p in d)


def test_mask():
    x = mix(32001)
    net = Screen()
    assert torch.equal(
        terms(net, x, "B")[1], terms(net, torch.cat([x[:32].flip(0), x[32:]]), "B")[1]
    )
    assert not torch.equal(terms(net, x, "S")[1], terms(net, x, "B")[1])


def test_incompatible():
    _, a, b = mixed_questions()
    assert int((a != b).sum()) == 6
    oracle = F.one_hot(a, 3)[None].double()
    assert two_questions(oracle, a, b)["mean"] == 2 / 3
    assert two_scores(torch.ones(24, 5), a, b)["mean"] <= 1 / 3 + 1e-10
    assert shared_test(Screen())["stored"]["conflict"] <= 0.5000001


def test_ambiguity():
    rows = np.array([[[2, 5, 1, 3], [2, 4, 1, 2], [3, 5, 1, 2]]])
    assert chronology(rows)[0] == 0
    assert survey([dict(ambiguous=True)])["all"]["episodes"] == 0


def test_panel():
    r = []
    for k, u in enumerate(CLASSES.numpy()):
        for t in [-1, 1]:
            for i in range(3):
                r.append(
                    dict(
                        key=k,
                        sign=t,
                        p="p",
                        month="z",
                        ambiguous=False,
                        complex=True,
                        **{
                            col: u * t
                            for col in [
                                "body",
                                "midpoint",
                                "oracle",
                                "trend",
                                "move",
                                "spread",
                                "raw",
                                "local",
                            ]
                        },
                    )
                )
    x = survey(r)["all"]
    assert x["used"] == 18 and x["scores"]["oracle_direct"]["avg"] == 1
    assert (
        x["scores"]["trend_abs"]["avg"] == 1
        and x["scores"]["trend_direct"]["opposite"] == 0
    )
