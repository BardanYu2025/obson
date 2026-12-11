import inspect

import numpy as np
import pytest
import torch

from src.baseline import dct_fields
from src.common import DESIGN
from src.data import Market
from src.inference import encode_prices
from src.loss import mixed_loss, per_window
from src.model import Learner
from src.prices import batch, inputs, quotes, targets, turning_edges
from src.prepare import BAR
from src.runtime import update, write_checkpoint, read_checkpoint

torch.set_num_threads(2)


def fixture():
    rng = np.random.default_rng(722)
    rows = np.zeros(1536, dtype=BAR)
    rows["time"] = 16000000 + np.arange(len(rows))
    o = 800 + np.cumsum(rng.choice([-1, 0, 1], len(rows)))
    c = o + rng.choice([-1, 0, 1], len(rows))
    rows["value"][:, :4] = np.column_stack(
        (o, np.maximum(o, c) + 1, np.minimum(o, c) - 2, c)
    )
    m = Market.__new__(Market)
    m.runs = [["x", "x1", 1, "train", 0, len(rows)]]
    m.bars = rows
    return m


def tiny(arm="local", loss_weights=None):
    return Learner(
        {
            **DESIGN,
            "width": 24,
            "layers": 2,
            "heads": 3,
            "ff_width": 48,
            "state": 32,
            "decoder_width": 24,
            "decoder_layers": 2,
            "decoder_heads": 3,
            "decoder_ff": 48,
            "address_channels": 4,
        },
        arm=arm,
        loss_weights=loss_weights,
    )


def test_input_boundary_and_no_activity_or_period_code():
    m = fixture()
    a = batch(m, [(0, 0)], True, "cpu")
    rows = m.bars.copy()
    rows["value"][:, 4:] = np.nan
    rows["value"][0, :4] *= 3
    x = inputs(rows[None, 1:513], [1])
    np.testing.assert_array_equal(a["x"][1], x[0])
    assert not x[0, 0, [3, 4, 5]].any()
    rows["time"] *= 5
    np.testing.assert_array_equal(inputs(rows[None, 1:513], [5]), x)
    rows["time"][26:] += 60
    q = inputs(rows[None, 1:513], [5])
    assert q[0, 25, 5] == pytest.approx(np.log1p(60) / 8)
    rows["value"][:, :4] *= 2
    np.testing.assert_array_equal(inputs(rows[None, 1:513], [5]), q)
    with pytest.raises(ValueError, match="Expected OHLC"):
        encode_prices(None, rows[:4], rows["time"][:4], [1], "cpu")


def test_anchor_geometry_direct_target_and_dct_payload():
    a = fixture().bars["value"][None, :512, :4]
    fields = targets(a)
    anchor = torch.tensor(a[:, 0, 0])
    rebuilt = quotes(torch.from_numpy(fields), anchor)
    np.testing.assert_allclose(rebuilt, a, rtol=2e-15)
    torch.testing.assert_close(
        quotes(torch.from_numpy(fields), anchor * 7), rebuilt * 7
    )
    code, approx = dct_fields(fields)
    assert code.nbytes == 3072 and code.size == 768 and approx.shape == (1, 512, 4)
    np.testing.assert_array_equal(approx[:, 0, 0], approx[:, 0, 1])
    assert (approx[..., 2:] >= 0).all()
    # Direct log levels: changing a middle close cannot move the next reconstructed price.
    fields[:, 200, 0] += 4
    np.testing.assert_array_equal(
        quotes(torch.from_numpy(fields), anchor)[:, 201:], rebuilt[:, 201:]
    )


def test_shared_turn_edge_deadband_and_group_budget():
    c = np.array([[100, 101, 100, 101, 102]], dtype=float)
    mask = torch.from_numpy(turning_edges(c))
    assert mask.tolist() == [[True, True, True, False]]
    fields = torch.zeros(1, 5, 4)
    fields[0, :, 0] = torch.tensor([0.0, 2.0, 0.0, 2.0, 4.0])
    scales = torch.ones(5)
    assert per_window(fields, fields, mask, scales).abs().max() == 0
    pred = fields * 0
    # SmoothL1 distance 2 -> 1.5; true turning legs also require a signed 1.25 bp margin.
    expected = 0.5 * (0.75 * 1.5 + 0.25 * 1.25) + 0.5 * 1.5
    assert per_window(pred, fields, mask, scales)[0, 2] == pytest.approx(expected)
    for flags, loss in [
        (torch.zeros_like(mask), 1.5),
        (torch.ones_like(mask), 0.75 * 1.5 + 0.25 * 1.25),
    ]:
        assert per_window(pred, fields, flags, scales)[0, 2] == pytest.approx(loss)
    threshold = 100 * np.exp(0.5 / 10000)
    assert not turning_edges(np.array([[100, threshold, 99]])).any()


def test_causal_encoder_single_state_and_three_gradients():
    torch.manual_seed(19)
    m = fixture()
    b = batch(m, [(0, 0)], True, "cpu")
    model = tiny()
    captures = []
    hook = model.encoder.blocks[-1].register_forward_hook(
        lambda mod, inp, out: captures.append(out.detach())
    )
    x = b["x"]
    state = model.encoder(x)
    changed = x.clone()
    changed[:, 310:] += 5
    model.encoder(changed)
    hook.remove()
    torch.testing.assert_close(captures[0][:, :310], captures[1][:, :310])
    assert list(inspect.signature(model.decode).parameters) == ["z"]
    torch.testing.assert_close(model.decode(state), model(x))
    audit = {}
    loss, terms = mixed_loss(model, b, audit)
    loss.backward()
    assert len(audit) == 3 and min(audit.values()) > 0
    assert terms.shape == (3,) and loss.item() == pytest.approx(
        (terms * model.loss_weights).sum().item()
    )
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
    )
    y = quotes(model.decode(state), torch.ones(2) * 100)
    assert (
        y.shape == (2, 512, 4)
        and torch.all(y[..., 2] <= y[..., [0, 3]].amin(-1))
        and torch.all(y[..., 1] >= y[..., [0, 3]].amax(-1))
    )
    assert torch.equal(y[:, 0, 0], torch.ones(2, dtype=torch.float64) * 100)


def test_production_dimensions_and_parameter_count():
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        net = Learner()
        z = net.encoder(torch.empty(2, 512, 6))
        assert z.shape == (2, 768) and net.decode(z).shape == (2, 512, 4)
        assert len(net.encoder.blocks) == len(net.decoder) == 16
        assert sum(p.numel() for p in net.parameters()) == 345674244


def test_microbatch_and_optimizer_resume(tmp_path):
    import copy

    torch.manual_seed(11)
    m = fixture()
    first = tiny()
    second = copy.deepcopy(first)
    opts = [torch.optim.AdamW(n.parameters(), lr=0.0002) for n in (first, second)]
    addresses = [(0, 0), (0, 301), (0, 131)]
    dev = torch.device("cpu")
    a = update(first, opts[0], m, 1, 2, dev, True, addresses)
    b = update(second, opts[1], m, 1, 3, dev, False, addresses)
    np.testing.assert_allclose(a[0], b[0], rtol=1e-5)
    for p, q in zip(first.parameters(), second.parameters()):
        torch.testing.assert_close(p, q, atol=2e-6, rtol=1e-5)
    write_checkpoint(
        tmp_path, first, opts[0], {"release": "test"}, 42, 1, 2, "test-chain"
    )
    with pytest.raises(ValueError, match="different run"):
        read_checkpoint(tmp_path, {"release": "different"}, 42)
    ck = read_checkpoint(tmp_path, {"release": "test"}, 42)
    restored = tiny()
    restored.load_state_dict(ck["model"])
    optimizer = torch.optim.AdamW(restored.parameters())
    optimizer.load_state_dict(ck["optimizer"])
    for n, opt in ((first, opts[0]), (restored, optimizer)):
        update(n, opt, m, 2, 2, dev, addresses=addresses)
    for p, q in zip(first.parameters(), restored.parameters()):
        torch.testing.assert_close(p, q, rtol=0, atol=0)
