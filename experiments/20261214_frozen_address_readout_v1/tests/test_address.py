import copy
import json
from pathlib import Path
import torch
import pytest
from src.data import targets, sample
from src.net import IntervalNet
from src.metrics import stats, turns, longest, order, paired, verdict
from src.readout import select, apply, features, fingerprint, load_parent, downstream
from src.run import analyze, sha

CFG = json.loads((Path(__file__).parents[1] / "configs/design.json").read_text())


def random_net(mode):
    torch.manual_seed(9001)
    n = IntervalNet()
    n.enc.configure(mode)
    return n.requires_grad_(False).eval()


def test_source_data():
    x, y = sample(99991, 13)
    assert x.shape == (13, 512, 6) and y.shape == (13, 8, 63)
    assert (x[:, :, 1] >= x[:, :, 3]).all() and (x[:, :, 0] >= x[:, :, 2]).all()
    assert torch.allclose(targets(x[:, :, 3]), y, atol=7e-6)
    assert torch.allclose(y.square().mean((1, 2)), torch.ones(13, dtype=y.dtype))
    assert not torch.equal(x, sample(99992, 13)[0])
    assert len({v[0] for v in CFG["streams"].values()}) == 3
    close = torch.arange(512, dtype=torch.float64)[None, :]
    t = targets(close)
    close[:, 64:] += 100
    assert torch.equal(t, targets(close))
    assert torch.equal(t, targets(2 * close + 1))


@pytest.mark.parametrize("mode", ["both", "static", "band", "channel"])
def test_frozen_stages(mode):
    net = random_net(mode)
    x, y = sample(20070, 64)
    f = features(net, x, check=True)
    assert list(f) == CFG["sources"]
    for k, v in f.items():
        assert v.shape == (64, 8, 192) and not v.requires_grad
    z = f["state"][:, 0].clone()
    x.zero_()
    y.zero_()
    for k, v in downstream(net, z).items():
        assert torch.equal(v, f[k])
    assert torch.equal(f["state"][:, 0], f["state"][:, -1])
    assert not torch.equal(f["query"][:, 0], f["query"][:, -1])


def test_same_capacity_and_independence():
    x = torch.randn(150, 8, 7).double()
    y = torch.randn(150, 8, 6).double()
    h, a = select(x, x, y, y, [0.01])
    xx = x[:, 2] - x[:, 2].mean(0)
    delta = y[:, 2] - y[:, 2].mean(0)
    K = xx.T @ xx
    w = torch.linalg.solve(
        K + 0.01 * K.diag().mean() * torch.eye(7, dtype=x.dtype), xx.T @ delta
    )
    assert torch.allclose(h["weight"][2], w)
    u, b = select(x * 3 + 4, x * 3 + 4, y, y, [0.01])
    assert torch.allclose(apply(u, x * 3 + 4), apply(h, x))
    y[:, 4].zero_()
    v, _ = select(x, x, y, y, [0.01])
    assert torch.equal(v["weight"][2], h["weight"][2]) and not v["weight"][4].any()
    assert a["selected"] == b["selected"] == 0.01


def test_counts_and_directions():
    d = torch.tensor([1.0, 2.0, -2.0, -2.0, 1.0, 1.0, 1.0, 0.0, 1.0])
    assert longest(d).item() == 3
    assert turns(d).tolist() == [0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0]
    assert turns(d, 2).numel() == 6
    assert order(d) == -order(-d)
    assert order(d) == order(d + 3)
    assert longest(d * 0) == 0
    _, y = sample(60001, 32)
    exact, g = stats(y, y)
    wrong, h = stats(-y, y)
    assert exact["f1"] == 1 and wrong["f1"] == 0
    assert exact["order"] == 1 and wrong["order"] == 0
    assert exact["actual"] == sum(x["actual"] for x in exact["by_address"])
    p = paired(g, h, dict(CFG, boot=50))
    assert p["f1_gain"]["ci95"] == [1, 1]


def test_parent_identity(tmp_path):
    net = random_net("both")
    f = tmp_path / "dummy.pt"
    torch.save(dict(model=net.state_dict(), seed=42, arm="both_replay", step=1024), f)
    m = dict(sha256=sha(f), seed=42, arm="both_replay", final=fingerprint(net))
    loaded = load_parent(f, m, CFG)
    assert fingerprint(net) == fingerprint(loaded) and not loaded.training
    for key, value in [
        ("seed", 43),
        ("arm", "static_replay"),
        ("sha256", "0"),
        ("final", "0"),
    ]:
        with pytest.raises(ValueError):
            load_parent(f, {**m, key: value}, CFG)


def test_tiny_restore():
    cfg = copy.deepcopy(CFG)
    cfg.update(
        streams={"calibrate": [8, 96], "design": [9, 33], "verify": [10, 63]},
        batch=16,
        boot=40,
        lambda_grid=[0.001, 0.01],
    )
    net = random_net("both")
    old = fingerprint(net)
    heads, des, out = analyze(net, cfg)
    assert fingerprint(net) == old
    assert all(
        v["weight"].numel() + v["intercept"].numel() == 97272 for v in heads.values()
    )
    _, _, again = analyze(net, cfg, heads)
    assert out == again
    v = dict(**des, **out, arm="both_replay")
    assert len(verdict({k: v for k in range(4)}, cfg)["runs"]) == 4
    assert len(out["groups"][0]) == 63


def test_gate_requires_both_errors_decrease():
    v = dict(
        arm="both_replay",
        scores=dict(
            state=dict(f1=0.58, missed=10, extra=11),
            query=dict(f1=0.52, missed=20, extra=15),
            local=dict(f1=0.91),
        ),
        controls=dict(wrong_address=dict(f1=0.21)),
        paired=dict(
            f1_gain=dict(delta=0.06, ci95=[0.01, 0.08]),
            mae_reduction=dict(delta=0.02, ci95=[0.01, 0.04]),
        ),
        sensitivity=dict(feasible=True),
    )
    rows = {k: copy.deepcopy(v) for k in range(4)}
    assert verdict(rows, CFG)["all_direct_better"]
    rows[1]["scores"]["state"]["extra"] = 16
    assert not verdict(rows, CFG)["all_direct_better"]


def test_frozen_learned_axes_do_not_collapse():
    net = random_net("both")
    net.enc.band.normal_()
    net.enc.channel.normal_()
    x, _ = sample(11033, 64)
    out = features(net, x, check=True)
    assert out["local"].shape == out["projected"].shape
    assert not torch.allclose(out["local"], out["projected"])
    assert not torch.allclose(out["routed"], out["average"])
    assert (out["state"].mean(-1).abs() < 1e-6).all()
