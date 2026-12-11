import copy

import numpy as np
import pytest
import torch

from src.balance import balanced_weights, parameter_digest
from src.common import DESIGN
from src.gradients import TrainingInstability, stability_check
from src.loss import loss_terms, per_window
from src.prices import (
    batch,
    local_features,
    physical_fields,
    price_inputs,
    quotes,
    targets,
)
from src.runtime import update
from test_autoencoder import fixture, tiny


def inverse_softplus(x):
    return x + torch.log(-torch.expm1(-x))


def raw_for(fields, scales, arm, gap_scale):
    p, b, u, d = fields.unbind(-1)
    base = (
        p / scales[0]
        if arm == "direct"
        else torch.cat((p[:, :1] * 0, torch.diff(p) - b[:, 1:]), dim=1) / gap_scale
    )
    return torch.stack(
        (
            base,
            b / scales[1],
            inverse_softplus(u / scales[2]),
            inverse_softplus(d / scales[3]),
        ),
        dim=-1,
    )


def test_input_features_and_cumulative_ohlc_are_exactly_compatible():
    rows = fixture().bars[None, :512].copy()
    rows["value"][:, 210:320, :4] *= 1.03  # Real gap in, and gap out.
    price = rows["value"][..., :4]
    f = torch.tensor(targets(price))
    x = price_inputs(price, rows["time"], [1])[..., :4]
    np.testing.assert_allclose(local_features(f), x, rtol=2e-7, atol=2e-7)
    scales = torch.tensor([312.0, 15.7, 8.6, 9.0, 15.9])
    raw = raw_for(f.float(), scales, "local", 1.0)
    decoded = physical_fields(raw, scales, "local", 1.0)
    restored = quotes(decoded, torch.tensor(price[:, 0, 0]))
    np.testing.assert_allclose(restored, price, rtol=2e-7, atol=2e-7)
    raw[:, 0, 0] = 10000  # No pre-window price can enter through first gap.
    torch.testing.assert_close(physical_fields(raw, scales), decoded, atol=0, rtol=0)
    assert torch.equal(restored[:, 0, 0], torch.tensor(price[:, 0, 0]))


def test_same_physical_path_gets_same_loss_under_both_parameterizations():
    b = batch(fixture(), [(0, 40)], False, "cpu")
    net = tiny()
    truth = b["target"]
    perturbed = truth.clone()
    perturbed[:, 100:200, 0] += 2
    fields = [
        physical_fields(
            raw_for(perturbed, net.scales, a, net.gap_scale),
            net.scales,
            a,
            net.gap_scale,
        )
        for a in DESIGN["arms"]
    ]
    values = [
        per_window(
            f, truth, b["turn_edges"], net.scales, net.feature_scales, b["x"][..., :4]
        )
        for f in fields
    ]
    torch.testing.assert_close(values[0], values[1], rtol=1e-5, atol=1e-7)
    assert (values[0] > 0).all()
    q = b["x"][..., :4].clone()
    q[:, 0, 3] = 1000
    untouched = per_window(
        fields[0],
        truth,
        b["turn_edges"],
        net.scales,
        net.feature_scales,
        b["x"][..., :4],
    )
    masked = per_window(
        fields[0], truth, b["turn_edges"], net.scales, net.feature_scales, q
    )
    torch.testing.assert_close(untouched, masked, atol=0, rtol=0)


def test_prefix_jacobian_and_drift_are_explicit():
    raw = torch.zeros(1, 512, 4, requires_grad=True)
    scales = torch.ones(5)
    f = physical_fields(raw, scales, "local", 1)
    gradient = torch.autograd.grad(f[..., 0].sum(), raw)[0]
    expected = torch.arange(512, 0, -1, dtype=torch.float32)
    torch.testing.assert_close(gradient[0, :, 1], expected)
    torch.testing.assert_close(gradient[0, 1:, 0], expected[1:])
    assert gradient[0, 0, 0] == 0
    changed = raw.detach().clone()
    changed[0, 200, 1] = 1
    levels = physical_fields(changed, scales)[..., 0]
    assert (levels[:, :200] == 0).all() and (levels[:, 200:] == 1).all()
    changed[..., 1] = 0.1
    assert physical_fields(changed, scales)[0, -1, 0] == pytest.approx(51.2)


def test_exact_paired_initialization_and_single_state_interface():
    torch.manual_seed(42)
    a = tiny("local")
    torch.manual_seed(42)
    b = tiny("direct")
    assert parameter_digest(a) == parameter_digest(b)
    x = batch(fixture(), [(0, 10)], False, "cpu")["x"]
    torch.testing.assert_close(a.encoder(x), b.encoder(x), atol=0, rtol=0)
    z = a.encoder(x)
    assert z.shape == (1, 32) and z.mean().abs() < 1e-6
    assert a.decode(z).shape == b.decode(z).shape == (1, 512, 4)
    assert not torch.allclose(a.decode(z)[..., 0], b.decode(z)[..., 0])


def test_audit_full_batch_matches_independent_gradients_and_actual_update():
    torch.manual_seed(130)
    net = tiny()
    reference = copy.deepcopy(net)
    market = fixture()
    addresses = [(0, 0), (0, 310)]
    b = batch(market, addresses, True, "cpu")
    terms, z = loss_terms(reference, b)
    params = list(reference.parameters())
    gs = []
    for j in range(3):
        gs.append(
            torch.cat(
                [
                    g.reshape(-1).detach().double()
                    for g in torch.autograd.grad(
                        reference.loss_weights[j] * terms[j], params, retain_graph=True
                    )
                ]
            )
        )
    g = torch.stack(gs)
    before = torch.cat([p.detach().reshape(-1) for p in net.parameters()])
    opt = torch.optim.AdamW(net.parameters(), weight_decay=0.05)
    _, _, audit = update(net, opt, market, 1, 1, torch.device("cpu"), True, addresses)
    delta = torch.cat([p.detach().reshape(-1) for p in net.parameters()]) - before
    np.testing.assert_allclose(
        audit["parameters"]["all"]["gram"], g @ g.T, rtol=3e-5, atol=2e-7
    )
    np.testing.assert_allclose(
        audit["task_dot_actual_adamw_delta"]["all"],
        g @ delta.double(),
        rtol=3e-5,
        atol=1e-9,
    )
    assert audit["windows"] == 4 and audit["distinct_pairs_in_update"] == 2
    assert audit["task_sum_vs_actual_gradient_relative_error"] < 2e-5
    assert min(audit["parameters"]["encoder"]["norms"]) > 0
    assert min(audit["parameters"]["decoder"]["norms"]) > 0


def test_calibration_is_shared_bounded_and_scale_invariant():
    data = np.array([[2.0, 4.0, 8.0], [4.0, 8.0, 16.0]])
    weights, norms, mult = balanced_weights(data)
    assert np.allclose(weights, balanced_weights(data * 12)[0])
    assert sum(weights) == pytest.approx(1) and min(weights) > 0
    assert max(mult) <= DESIGN["balance_ratio_limit"]
    with pytest.raises(ValueError):
        balanced_weights([[0, 1, 2]])


def test_stability_requires_persistent_evidence_and_stops_before_update(monkeypatch):
    monkeypatch.setitem(DESIGN, "gradient_reference_steps", 2)
    monkeypatch.setitem(DESIGN, "gradient_repeat_limit", 2)
    state = {}
    stability_check(state, 1, 1)
    stability_check(state, 1, 2)
    stability_check(state, 101, 3)
    stability_check(state, 1, 4)
    stability_check(state, 101, 5)
    with pytest.raises(TrainingInstability, match="Sustained"):
        stability_check(state, 101, 6)
    with pytest.raises(TrainingInstability, match="Unsafe"):
        stability_check({}, float("inf"), 1)
    torch.manual_seed(55)
    net = tiny()
    before = {k: v.clone() for k, v in net.state_dict().items()}
    monkeypatch.setitem(DESIGN, "max_gradient_norm", 1e-20)
    opt = torch.optim.AdamW(net.parameters())
    with pytest.raises(TrainingInstability):
        update(net, opt, fixture(), 1, 1, torch.device("cpu"), addresses=[(0, 0)])
    assert all(torch.equal(v, net.state_dict()[k]) for k, v in before.items())
    assert not opt.state
