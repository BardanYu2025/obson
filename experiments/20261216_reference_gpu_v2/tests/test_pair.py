"""Counterfactual controls, true state round trips and exact continuation on toy series."""

import numpy as np
import pytest
import torch
from src import data, history, train, facts, net
from src.identity import CFG

CPU = torch.device("cpu")
torch.set_num_threads(1)


def sample(n=9, seed=124):
    rng = np.random.default_rng(seed)
    c = 10000.0 + rng.integers(-6, 7, (n, 513)).cumsum(1)
    o = c + rng.integers(-4, 5, c.shape)
    return np.stack([o, np.maximum(o, c) + 2, np.minimum(o, c) - 1, c], 2)


def batch(seed=124):
    return train.tensors(data.as_inputs(sample(seed=seed)), CPU)


def test_each_origin_and_same_reference_channel():
    x, t, _ = batch()
    m, n = train.Pair(42, CPU).models
    outputs = []
    for model in (m, n):
        model.summary.embedding.register_forward_pre_hook(
            lambda _, args: outputs.append(args[0].detach())
        )
    h, u, _ = m.encode(t, x)
    k, v, _ = n.encode(t, x)
    assert torch.equal(h, k) and not torch.equal(u, v)
    a, b = outputs
    c = x[..., 3]
    assert torch.equal(a[..., 9:], b[..., 9:])
    assert torch.equal(a[..., 8], torch.asinh(c))
    assert torch.equal(b[..., 8], torch.asinh(c - c[:, -1:]))
    assert torch.equal(b[..., 13], torch.asinh(c[:, -1:] / 8).expand_as(c))
    assert a.shape[-1] == 15
    assert torch.equal(b[:, 8:, 0], b[:, :-8, 8])


def test_counterfactual_same_origin_equals_after_two_updates():
    ab = train.Pair(42, CPU)
    assert ab.initial != train.Pair(43, CPU).initial
    left, right = ab.models
    assert sum(p.numel() for p in left.parameters()) == 16038
    for p, q in zip(left.parameters(), right.parameters(), strict=True):
        assert torch.equal(p, q) and p.data_ptr() != q.data_ptr()
    right.arm = left.arm
    for i in (124, 125):
        ab.advance(batch(i), audit=True)
        assert ab.history[-1][0] == ab.history[-1][1]
        assert train.fingerprint(left) == train.fingerprint(right)
        for a, b in zip(*(o.state.values() for o in ab.optimizers), strict=True):
            for k in a:
                assert torch.equal(a[k], b[k]) and a[k].data_ptr() != b[k].data_ptr()
    assert ab.audit[0]["norms"] == ab.audit[1]["norms"]


def test_reversed_execution_changes_only_order():
    a, b = train.Pair(43, CPU), train.Pair(43, CPU)
    b.models.reverse()
    b.optimizers.reverse()
    for t in (124, 125):
        inputs = batch(t)
        a.advance(inputs)
        b.advance(inputs)
    assert a.history[-1] == b.history[-1][::-1]
    assert [train.fingerprint(m) for m in a.models] == [
        train.fingerprint(m) for m in reversed(b.models)
    ]


def test_locks_common_inputs_and_losses(monkeypatch):
    pair = train.Pair(43, CPU)
    original = train.losses
    seen = []

    def wrap(model, common, idx):
        seen.append((tuple(map(id, common)), idx))
        out = original(model, common, idx)
        w = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.25])
        torch.testing.assert_close(out[0], out[1] @ w / 5.25)
        return out

    monkeypatch.setattr(train, "losses", wrap)
    pair.advance(batch(), audit=True)
    assert seen[0] == seen[1] and len(seen) == 2
    for item in pair.audit:
        norms = item["norms"]
        assert len(norms) == 7
        assert norms[6][0] == 0 < norms[6][1] and norms[1][1] == 0

    def change(model, common, idx):
        common[0].add_(0)
        return original(model, common, idx)

    monkeypatch.setattr(train, "losses", change)
    with pytest.raises(RuntimeError, match="mutated"):
        pair.advance(batch())


def test_joint_restore_with_moments_and_rejections(tmp_path):
    table = np.arange(96 * 3).reshape(3, 96)
    a = train.Pair(42, CPU)
    a.advance(batch(), True)
    a.checkpoint(tmp_path, "frozen", table)
    b = train.Pair(42, CPU)
    b.restore(tmp_path, "frozen", table)
    for m in (a, b):
        m.advance(batch(37))
    assert a.history == b.history
    assert [train.fingerprint(m) for m in a.models] == [
        train.fingerprint(m) for m in b.models
    ]
    with pytest.raises(ValueError):
        b.restore(tmp_path, "other", table)
    with pytest.raises(ValueError):
        b.restore(tmp_path, "frozen", table + 1)
    with pytest.raises(ValueError):
        train.Pair(43, CPU).restore(tmp_path, "frozen", table)
    (tmp_path / "step-1.pt").write_bytes(b"bad")
    with pytest.raises(ValueError):
        b.restore(tmp_path, "frozen", table)
    assert train.rate(256) == CFG["lr"]
    assert train.rate(4096) == pytest.approx(0.00025)
    with pytest.raises(ValueError):
        train.rate(4097)


def test_no_hidden_values_in_masked_match():
    m = train.Pair(42, CPU).models[0]
    x = batch()[2]
    for phase in range(4):
        a = m.cards(x, phase)
        altered = x.clone()
        altered[:, :, (torch.arange(64) - phase) % 4 == 2] += 300.0
        b = m.cards(altered, phase)
        assert torch.equal(a[0], b[0]) and not torch.equal(a[1], b[1])
        assert a.shape == (2, len(x), 2, 256)


def test_independent_anchors_and_price_replay():
    q = sample()
    x, t, card = data.as_inputs(q)
    np.testing.assert_array_equal(t[: len(q), 2:], t[len(q) :, 1:-1])
    np.testing.assert_array_equal(t[:, 0, 0], 0.0)
    np.testing.assert_allclose(
        net.prices(torch.tensor(t, dtype=torch.float64)), x, atol=0.0001
    )
    q[:, :1] *= 2
    new = data.as_inputs(q)
    for old, a in zip([x, t], new[:2], strict=True):
        np.testing.assert_array_equal(old[len(q) :], a[len(q) :])
    np.testing.assert_array_equal(card, new[2])
    q[0, 0, 1] = 1
    with pytest.raises(ValueError):
        data.as_inputs(q)


def test_precise_cut_and_invalid_quote_checks():
    q = sample()
    q[0, 1, 3] = q[0, -1, 3] + 1.0e-9
    q[0, 1, 2] = 1.0
    q[0, 1, 1] = 20000.0
    with pytest.raises(ValueError, match="comparison"):
        data.as_inputs(q)
    q[0, 1, 2] = np.nan
    with pytest.raises(ValueError):
        data.as_inputs(q)


def test_rounding_stable_edges_and_flat():
    a = train.Pair(43, CPU)
    a.advance(batch())
    for m in a.models:
        x, t, _ = batch()
        h, u, f, p = history.read_state(m, t, x)
        assert h.dtype == u.dtype == torch.float16 and u.shape[1:] == (8, 32)
        assert torch.equal(h[:9, 6:], h[9:, 5:-1]) and torch.equal(
            f[:9, 10:], f[9:, 9:-1]
        )
        assert torch.isfinite(p).all()
        hh, _, ff, pp = history.read_state(m, torch.zeros_like(t), torch.zeros_like(x))
        for z in (hh, ff, pp):
            assert not z.count_nonzero()
        altered = h.clone()
        altered[0, -1, 0] += 1
        with pytest.raises(ValueError):
            history.ensure_stable(altered, f)


def test_chart_and_turn_metrics_do_not_mix_quote_units():
    q = sample()
    x, t, _ = data.as_inputs(q)
    rows = history.errors(q, t, x, t)
    report = history.summarize(rows, 1, np.array(["x"] * 4 + ["y"] * 5))
    assert report["passed"] and report["metrics"]["overlap"] < 0.0001
    assert set(report["metrics"]["quote_mae_by_product"]) == {"x", "y"}
    assert "quote_mae" not in report["metrics"]
    assert not history.summarize(
        history.errors(q, t, np.zeros_like(x), t), 1, np.array(["x"] * 9)
    )["passed"]


def test_marks_direct_strict_counts_and_ties():
    x, t, cards = batch()
    marks, y = facts.training_facts(x)
    c = x.numpy()[:, :, 3]
    for j, s in enumerate((1, -1)):
        for i, n in enumerate([1, 2, 4, 8]):
            actual = facts.entries(s * c[:, :-1], s * c[:, -1], n)
            np.testing.assert_array_equal(actual, marks[:, :, i + 4 * j].sum(1))
    assert y.shape == (len(x), 14)
    np.testing.assert_array_equal(
        facts.entries(np.array([[3, 3, 3, 2, 3, 3, 3, 3]]), np.array([2]), 3), [2]
    )
