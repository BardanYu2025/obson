import torch
from src.exchange import pack, slots, labels
from src.probes import probes, score
from src.replay import start, fingerprint
from src.audit import capture, judge
from src.identity import CFG, ROOT, read


def test_separation():
    a, b = slots(0), slots(1)
    assert torch.cat((a, b)).unique(dim=0).size(0) == 2 * CFG["families"]
    assert (torch.cat((a, b)).diff(dim=1) >= 2).all()


def test_combinations():
    for s in (0, 1):
        for name, (x, y) in pack(s).items():
            p = x.view(-1, 2, 32, 4)
            assert torch.equal(*p.sort(dim=2).values.unbind(1))
            assert (y.view(-1, 2).sum(1) == 0).all()
            assert (x[:, 0, 0] == 0).all()
            assert torch.equal(p[:, 0, :4], p[:, 1, :4]) and torch.equal(
                p[:, 0, -8:], p[:, 1, -8:]
            )
            assert (x[:, :, 1].argmax(1) != x[:, :, 2].argmin(1)).all()
            if name == "context":
                # Position-wise nonlinear encodings also cancel under the mixed contrast.
                t = x.double().sin().reshape(-1, 4, 128)
                assert (t * y.view(-1, 4, 1)).sum(1).abs().max() < 1e-12


def test_quadratic_witness():
    u = torch.tensor([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]])
    y = u.prod(1)
    a = probes(u, u, y, y, 4, True)
    assert a["linear"]["complete"] == 0 and a["quadratic"]["complete"] == 1
    assert a["interaction_fraction"] == 0
    b = torch.cat([u, y[:, None]], 1)
    c = probes(b, b, y, y, 4, True)
    assert c["linear"]["complete"] == 1 and c["interaction_fraction"] > 0


def test_tail_null_and_oracle():
    x, t = pack(1)["context"]
    v = x[:32, -8:].flatten(1)
    results = probes(v, v, t[:32], t[:32], 4, True)
    assert (
        results["interaction_fraction"] is None
        and results["quadratic"]["complete"] == 0
    )
    assert score(labels(x), t, 4)["complete"] == 1


def test_identical_peak_ties():
    x = torch.ones(3, 32, 4)
    x[:, 3, 1] = 2
    x[0, 3, 2] = 0
    x[1, 2, 2] = 0
    x[2, 4, 2] = 0
    assert labels(x).tolist() == [0, -1, 1]
    x[:, :, 1] = 1
    assert not labels(x).any()


def test_no_batch_hint():
    net = start(872).eval()
    x, _ = pack(0)["context"]
    x = x[:32]
    a, p = capture(net, x)
    idx = torch.randperm(len(x))
    b, q = capture(net, x[idx])
    for k, v in a.items():
        torch.testing.assert_close(v[idx], b[k])
    torch.testing.assert_close(p[idx], q)
    assert a["state"].shape == (32, 4094)
    assert not a["state"].requires_grad


def test_metadata():
    docs = read(ROOT / "configs/parents.json")
    for s in CFG["seeds"]:
        a, b = [docs["records"][f"{k}-{s}"] for k in CFG["arms"]]
        assert a["start"] == b["start"] == fingerprint(start(s))
        assert a["exposure"] == b["exposure"] and a["end"] != b["end"]


def test_decision():
    def example(full, acc, price):
        return dict(
            context=dict(
                state=dict(linear=dict(complete=full, single=acc)),
                both_positions=dict(complete=price),
            )
        )

    a = example(0.18, 0.75, 0.0)
    b = example(0.28, 0.75, 1.0)
    assert all(judge(a, b).values())
    assert not judge(b, b)["improvement"]
    assert not judge(a, example(0.5, 0.8, 0.75))["recover"]
