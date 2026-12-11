import copy
import inspect
import numpy as np
import pytest
import torch

from src.common import DESIGN
from src.balance import balanced_weights
from src.joint import (
    training_batch,
    mask_inputs,
    hidden_positions,
    full_terms,
    state_values,
    task_backward,
    replay_encoder,
    vicreg,
)
from src.loss import LABELS, per_window
from src.model import Learner
from src.prices import batch, local_features, targets, quotes
from src.runtime import update, write_checkpoint, read_checkpoint
from test_autoencoder import fixture, tiny


def test_mask_counterfactual_no_hidden_price_leaks_or_position_deletion():
    market = fixture()
    addresses = [(0, 0), (0, 100)]
    original = batch(market, addresses, True, "cpu")
    hidden = torch.zeros(4, 512, dtype=torch.bool)
    hidden[:, 199:207] = True
    visible = mask_inputs(original["x"], hidden)
    # Check each window independently; changing hidden OHLC also changes next-bar gap.
    for i, (run, start) in enumerate(addresses + [(0, 1), (0, 101)]):
        altered = fixture()
        altered.bars["value"][start + 199 : start + 207, :4] *= 1.13
        x = batch(altered, [(run, start)], False, "cpu")["x"]
        torch.testing.assert_close(
            mask_inputs(x, hidden[i : i + 1]), visible[i : i + 1], rtol=0, atol=0
        )
    assert visible.shape == (4, 512, 7)
    assert not visible[:, 199:208, 3:5].any()
    assert visible[:, 199:207, 6].all()
    torch.testing.assert_close(visible[..., 5], original["x"][..., 5])


def test_masks_reproducible_by_step_address_not_microbatch_or_order():
    addr = [(0, 0), (0, 100), (0, 400)]
    m = hidden_positions(addr, 17)
    assert np.all(m.sum(1) == 64)
    for row in m:
        edges = np.diff(np.r_[False, row, False].astype(int))
        assert (np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)).max() <= 8
    assert not np.array_equal(m, hidden_positions(addr, 18))
    chunks = [hidden_positions([a], 17) for a in addr]
    np.testing.assert_array_equal(
        m, np.stack([x[0] for x in chunks] + [x[1] for x in chunks])
    )


def test_cached_gradients_equal_direct_graph_for_all_four_tasks():
    torch.manual_seed(4)
    net = tiny()
    b = training_batch(fixture(), [(0, 0), (0, 100), (0, 400)], 5, "cpu")
    direct = full_terms(net, b)
    assert direct.shape == (4,)
    assert tuple(LABELS) == (
        "reconstruction",
        "difference",
        "similarity",
        "masked_reconstruction",
    )
    (direct * net.loss_weights).sum().backward()
    expected = {name: p.grad.clone() for name, p in net.named_parameters()}
    assert all(torch.isfinite(x).all() for x in expected.values())
    for chunk in (2, 4, 12):
        net.zero_grad(set_to_none=True)
        values = state_values(net, b, chunk)
        gradient = torch.zeros_like(values)
        terms = []
        for t in range(4):
            val, g = task_backward(
                net, b, values, t, net.loss_weights[t], chunk, replay=False
            )
            assert g.norm() > 0
            gradient += g
            terms.append(val)
        replay_encoder(net, b, values, gradient, chunk)
        torch.testing.assert_close(torch.stack(terms), direct, rtol=2e-5, atol=2e-6)
        for name, p in net.named_parameters():
            torch.testing.assert_close(p.grad, expected[name], rtol=3e-4, atol=3e-6)


def test_difference_consumes_full_subtraction_and_both_states_get_gradients():
    from src.joint import difference

    net = tiny()
    b = training_batch(fixture(), [(0, 0), (0, 100)], 3, "cpu")
    a = torch.randn(2, 32, requires_grad=True)
    z = torch.randn(2, 32, requires_grad=True)
    captured = []
    hook = net.delta_head.register_forward_pre_hook(
        lambda m, inp: captured.append(inp[0].detach())
    )
    term = difference(net, a, z, b)
    ga, gb = torch.autograd.grad(term, (a, z))
    hook.remove()
    torch.testing.assert_close(captured[0], z - a)
    torch.testing.assert_close(ga, -gb)
    assert ga.norm() > 0
    assert list(inspect.signature(net.difference).parameters) == ["delta"]


def test_global_similarity_variance_not_per_microbatch():
    a = torch.tensor([[1.0, 0.0], [2.0, 1.0], [3.0, 0.0], [4.0, 2.0]])
    b = a + 0.2
    full = vicreg(a, b)
    partial = (vicreg(a[:2], b[:2]) + vicreg(a[2:], b[2:])) / 2
    assert abs(full - partial) > 0.01
    assert vicreg(torch.zeros_like(a), torch.zeros_like(a)) > 0
    with pytest.raises(ValueError):
        vicreg(a[:1], b[:1])


def test_all_tasks_each_update_audit_and_checkpoint_resume(tmp_path):
    torch.manual_seed(11)
    first = tiny()
    second = copy.deepcopy(first)
    market = fixture()
    addr = [(0, 0), (0, 301), (0, 131)]
    opts = [
        torch.optim.AdamW(n.parameters(), betas=(0.9, 0.95), weight_decay=0.05)
        for n in (first, second)
    ]
    a = update(first, opts[0], market, 1, 1, torch.device("cpu"), True, addr)
    b = update(second, opts[1], market, 1, 3, torch.device("cpu"), False, addr)
    np.testing.assert_allclose(a[0], b[0], rtol=2e-5, atol=2e-6)
    assert a[2]["tasks"] == list(LABELS)
    assert len(a[2]["parameters"]["encoder"]["gram"]) == 4
    assert min(a[2]["parameters"]["encoder"]["norms"]) > 0
    assert a[2]["task_sum_vs_actual_gradient_relative_error"] < 1e-6
    for p, q in zip(first.parameters(), second.parameters()):
        torch.testing.assert_close(p, q, rtol=2e-5, atol=3e-6)
    assert len(opts[0].state) == sum(1 for _ in first.parameters())
    write_checkpoint(
        tmp_path, first, opts[0], {"release": "synthetic"}, 42, 1, 1, "chain"
    )
    saved = read_checkpoint(tmp_path, {"release": "synthetic"}, 42)
    restored = tiny()
    restored.load_state_dict(saved["model"])
    optimizer = torch.optim.AdamW(restored.parameters())
    optimizer.load_state_dict(saved["optimizer"])
    for net, opt in ((first, opts[0]), (restored, optimizer)):
        update(net, opt, market, 2, 1, torch.device("cpu"), False, addr)
    for p, q in zip(first.parameters(), restored.parameters()):
        torch.testing.assert_close(p, q, rtol=0, atol=0)


def test_task_weight_floors_and_nonfinite_calibration():
    for values in ([[1, 1, 1, 1]], [[1e9, 1e-9, 1e-8, 1e-7]], [[1e-9, 1e8, 1e8, 1e8]]):
        w, _, _ = balanced_weights(values)
        assert sum(w) == pytest.approx(1)
        assert w[0] >= 0.5 and min(w[1:]) >= 0.05
    with pytest.raises(ValueError):
        balanced_weights([[1, 0, 1, 1]])


def test_causal_single_state_and_full_price_geometry():
    net = tiny()
    b = batch(fixture(), [(0, 0)], False, "cpu")
    captures = []
    h = net.encoder.blocks[-1].register_forward_hook(
        lambda m, i, o: captures.append(o.detach())
    )
    state = net.encoder(b["x"])
    altered = b["x"].clone()
    altered[:, 300:, :4] += 1
    net.encoder(altered)
    h.remove()
    torch.testing.assert_close(
        captures[0][:, :300], captures[1][:, :300], atol=0, rtol=0
    )
    pred = quotes(net.decode(state), torch.tensor([100.0]))
    assert pred.shape == (1, 512, 4)
    assert (pred[..., 1] >= pred[..., [0, 3]].amax(-1)).all()
    assert (pred[..., 2] <= pred[..., [0, 3]].amin(-1)).all()
    assert pred[0, 0, 0] == 100
    assert list(inspect.signature(net.decode).parameters) == ["z"]


def test_physical_roundtrip_and_true_local_losses_zero():
    bars = fixture().bars["value"][None, :512, :4]
    truth = torch.tensor(targets(bars))
    np.testing.assert_allclose(
        quotes(truth, torch.tensor(bars[:, 0, 0])), bars, rtol=2e-15
    )
    from src.prices import turning_edges

    flags = torch.tensor(turning_edges(bars[..., 3]))
    assert per_window(truth, truth, flags, torch.ones(5)).abs().max() == 0


def test_production_dimensions_without_real_weights():
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        net = Learner()
        z = net.encoder(torch.empty(2, 512, 7))
        assert z.shape == (2, 768)
        assert net.decode(z).shape == (2, 512, 4)
        assert net.difference(z).shape == (2, 2, 4)
        assert net.similarity(z).shape == (2, 128)
        assert len(net.encoder.blocks) == len(net.decoder) == 16


def test_mask_and_difference_match_independent_scalar_arithmetic():
    from src.joint import masked_reconstruction, difference
    from src.prices import turning_edges

    m = fixture()
    b = training_batch(m, [(0, 0), (0, 100)], 9, "cpu")
    prediction = b["target"].clone()
    prediction[..., 0] += torch.linspace(-2, 3, 512)
    prediction[..., 1] += 0.7
    net = tiny()
    net.decode = lambda z: prediction
    value = float(masked_reconstruction(net, torch.zeros(4, 32), b))
    f = local_features(prediction).numpy()
    target = b["x"][..., :4].numpy()
    hidden = b["hidden"].numpy()
    flags = b["turn_edges"].numpy()
    fs = net.period_feature_scales[0].numpy()
    sc = float(net.period_loss_scales[0, 4])

    def huber(x):
        a = abs(x)
        return 0.5 * x * x if a < 1 else a - 0.5

    values = []
    truth = b["target"].numpy()
    pred = prediction.numpy()
    for w in range(4):
        fields = []
        for col in range(4):
            valid = [
                i
                for i in range(512)
                if (
                    hidden[w, i]
                    if col < 3
                    else i > 0 and (hidden[w, i] or hidden[w, i - 1])
                )
            ]
            fields.append(
                np.mean(
                    [
                        huber(float((f[w, i, col] - target[w, i, col]) / fs[col]))
                        for i in valid
                    ]
                )
            )
        groups = [[], []]
        for i in range(511):
            if not (hidden[w, i] or hidden[w, i + 1]):
                continue
            actual = float(truth[w, i + 1, 0] - truth[w, i, 0])
            guess = float(pred[w, i + 1, 0] - pred[w, i, 0])
            error = huber((guess - actual) / sc)
            if flags[w, i]:
                error = (
                    0.75 * error
                    + 0.25
                    * max(0, (abs(actual) + 0.5) / 2 - np.sign(actual) * guess)
                    / sc
                )
            groups[int(flags[w, i])].append(error)
        edge = np.mean([np.mean(g) for g in groups if g])
        values.append(0.5 * np.mean(fields) + 0.5 * edge)
    assert value == pytest.approx(np.mean(values), rel=2e-5, abs=2e-6)
    expected = torch.stack((b["x"][2:, -1, :4], b["x"][:2, 0, :4]), 1)
    net.difference = lambda d: expected
    assert difference(net, torch.zeros(2, 32), torch.ones(2, 32), b) == 0


def test_rejects_disabled_task_and_diagnostics_keep_masks(tmp_path):
    from src.diagnostics import task_diagnostics

    with pytest.raises(ValueError, match="mandatory"):
        tiny(loss_weights=[0.8, 0.1, 0.1, 0])
    with pytest.raises(ValueError, match="mandatory"):
        tiny(loss_weights=[float("nan"), 0.1, 0.1, 0.1])
    m = fixture()
    m.training = lambda step: [(0, 0), (0, 100)]
    net = tiny().eval()
    task_diagnostics(net, m, torch.device("cpu"), tmp_path, 0)
    import json

    d = json.loads((tmp_path / "tasks/0.json").read_text())
    assert d["tasks"] == list(LABELS) and not d["selection_use"]
    with np.load(tmp_path / "tasks/0.npz") as a:
        assert a["hidden"].shape == (4, 512)
        assert a["delta_target"].shape == (2, 2, 4)


def test_bf16_replay_does_not_reuse_detached_autocast_weight_cache():
    torch.manual_seed(31)
    net = tiny()
    b = training_batch(fixture(), [(0, 0), (0, 100)], 3, "cpu")
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=True):
        with pytest.raises(RuntimeError, match="cache_enabled=False"):
            state_values(net, b, 2)
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        values = state_values(net, b, 2)
        gradients = torch.zeros_like(values)
        for task in range(4):
            _, g = task_backward(
                net, b, values, task, net.loss_weights[task], 2, replay=False
            )
            gradients += g
        replay_encoder(net, b, values, gradients, 2)
    for name, p in net.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        if name.startswith("encoder."):
            assert p.grad.norm() > 0, name
