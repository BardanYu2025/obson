import copy
import json
from pathlib import Path
import torch
import pytest
from src.net import harmonics, analyse, synthesize, sliding_fields, overlap_average
from src.signals import make, pack, crop, normalize
from src.fit import init, fingerprint, train_one
from src.offsets import across_windows, decision
from src.judge import evaluate, summarize_gradients

D = json.loads((Path(__file__).parents[1] / "configs/design.json").read_text())


def test_basis_energy_and_rotation():
    basis = harmonics()
    a = basis.flatten(0, 1)
    assert a.shape == (192, 512)
    assert torch.allclose(a @ a.T, torch.eye(192), atol=2e-6)
    h = torch.randn(5, 512, 3)
    v = analyse(h, basis)
    r = synthesize(v, basis)
    assert torch.allclose(analyse(r, basis), v, atol=3e-6)
    for k in [1, 3, 8, 11]:
        other = synthesize(analyse(h.roll(k, 1), basis), basis)
        assert torch.allclose(other, r.roll(k, 1), atol=3e-6)


def test_every_bar_once_no_wraparound():
    x = torch.randn(4, 512, 6)
    p = sliding_fields(x)
    assert torch.equal(p[:, 7::8], x.reshape(4, 64, 48))
    assert not p[:, 0, :42].any()
    assert torch.equal(p[:, 0, 42:], x[:, 0])
    a = torch.randn(3, 512, 3)
    assert torch.allclose(overlap_average(sliding_fields(a)), a, atol=1e-6)


def test_starts_have_identical_contents():
    x, a, _ = make(4567, 4, 16, "recurrence", blocks=34)
    x = x[:, 0, 0]
    assert x.size(1) == 545
    for t in range(17):
        assert torch.equal(crop(x[:, t : t + 512], a - t), crop(x, a))


def test_initialization_and_control():
    left, _, _ = init(231, "cpu", D)
    right, _, _ = init(231, "cpu", D, True)
    assert fingerprint(left) == fingerprint(right)
    x = make(123, 2, 16)[0][:, :512]
    assert torch.equal(
        left.enc(normalize(x[:, :64])[0]), right.enc(normalize(x[:, :64])[0])
    )
    p = normalize(x)[0]
    h = left.enc.inp(p.reshape(16, 64, 48))
    h = h + 0.3 * left.enc.local(
        torch.cat((torch.cat((torch.zeros_like(h[:, :1]), h[:, :-1]), 1), h), 2)
    )
    z = left.enc.squeeze["512"](h).flatten(1)
    assert torch.equal(left.enc(p), left.enc.norm(z + 0.10 * left.enc.mix(z)))
    assert not torch.equal(left.enc(p), right.enc(p))


@pytest.mark.parametrize("mode", [False, True])
def test_balance_gradient_and_no_child_leak(mode):
    cfg = copy.deepcopy(D)
    net, teacher, opt = init(754, "cpu", cfg, mode)
    p, c, i, b = pack(*make(8765, 2, 18))
    z = net.enc(p)
    backup = net.query(z, i)[0].clone()
    data = pack(*make(997, 0, 8))
    _, row = train_one(net, teacher, opt, data, (1, 1), cfg, True, True)
    assert 0.005 <= row["travel_weight"] <= 0.5
    if 0.005 < row["travel_weight"] < 0.5:
        assert abs(row["norm"][3] / row["norm"][4] - 1) < 1e-4
    assert not torch.equal(backup, net.query(z, i)[0])
    z = net.enc(p)
    q = net.query(z, i)[0]
    p.zero_()
    c.zero_()
    assert torch.equal(q, net.query(z.clone(), i)[0])
    assert D["weights"]["travel"] == 0.5


def test_evaluator_dimensions_and_gate_dry_run():
    c = dict(
        D,
        calibration_stream=77,
        evaluation_stream=78,
        phase_stream=79,
        walk_stream=80,
        probe_n=64,
        pairs=64,
        phase_pairs=8,
    )
    group = {}
    for mode in [False, True]:
        net, t, opt = init(115, "cpu", c, mode)
        i = "rolling" if mode else "block"
        _, row = train_one(net, t, opt, pack(*make(985, 1, 8)), (1, 1), c, True)
        g = summarize_gradients([row], c)
        o = across_windows(net, c)
        for v in o.values():
            assert v["path_shift"][0] == 0
            assert len(v["mae"]) == 17
        metrics = evaluate(net, c)
        for k in ["initial", "replay", "fixed", "balanced"]:
            group[i + "_" + k] = dict(
                metrics=metrics, offsets=o, gradient=g, audit=[row]
            )
    decisions = decision({"115": group}, c)
    # Matched recipe scores imply no improvement; do not assume the two architectures tie.
    assert not any(decisions["balance"].values())
    tied = {k: group[k.replace("rolling_", "block_")] for k in group}
    decisions = decision({"115": tied}, c)
    assert not decisions["main_stability"]
    assert not decisions["candidates"]
