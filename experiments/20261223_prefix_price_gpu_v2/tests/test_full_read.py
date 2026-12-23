"""Synthetic controls: batch arithmetic, genuine leaks, full-history claims."""

import numpy as np
import pytest
import torch
from src.evaluate import intervene, prices, states
from src.net import Model
from src.prefix import every_prefix, summarize, verify_isolated
from src.trace import trace


def sample():
    torch.manual_seed(24)
    m = Model(8, 12, 48).eval()
    close = np.arange(16.0).reshape(2, 8) + 1000.0
    q = np.stack([close, close + 1, close - 1, close], 2)
    return m, q, np.ones(2), [["mock", "a", 0, b] for b in range(2)]


def test_slot_and_deliberate_lookahead(monkeypatch):
    m, q, tick, rows = sample()
    forward = m.encoder.forward

    def shifted(x, anchor, start):
        offset = torch.arange(len(x), device=x.device)[:, None, None].float() * 0.125
        return forward(x, anchor, start) + offset

    monkeypatch.setattr(m.encoder, "forward", shifted)
    out = trace(m, q, tick, rows, 1.0, "cpu", None)
    assert len(out["by_bar"]) == 4

    def leaky(x, anchor, start):
        return shifted(x, anchor, start) + x[:, 1, 2][:, None, None]

    monkeypatch.setattr(m.encoder, "forward", leaky)
    with pytest.raises(ValueError, match="Later wick"):
        trace(m, q, tick, rows, 1.0, "cpu", None)


def test_slot_only_code_is_not_a_wick_signal(monkeypatch):
    m, q, tick, _ = sample()

    def fake_encoder(x, a, start):
        g = torch.arange(48)[None, None, :] + 1
        return (
            g.expand(len(x), len(x[0]) - start, -1).float()
            + torch.arange(len(x))[:, None, None]
        )

    monkeypatch.setattr(m.encoder, "forward", fake_encoder)
    controls = intervene(m, q, tick, 1.0, "cpu", True)
    for side in controls.values():
        assert side["all_rate"] == 0
        assert all(row[0] == row[7] for row in side["oldest_first"])


def test_triangle_and_complete_are_different(tmp_path):
    m, q, tick, _ = sample()
    result = every_prefix(m, q, tick, 1.0, "cpu", tmp_path, states, prices)
    assert result["bar_questions"] == 72
    assert len(result["by_length_oldest_first"]) == 8
    verify_isolated(m, 1.0, "cpu", tmp_path / "isolated.npz")
    with np.load(tmp_path / "all-prefixes.npz") as f:
        counts = f["counts"][:, :, 4]
        assert counts.sum() == result["bar_hits"]
        assert np.triu(counts, 1).sum() == 0
        assert int(f["complete"].sum()) == result["complete_prefixes"]
    biased = q.copy()
    biased[:, ::2, 1] += 2
    v, _, _, good = summarize(q, biased, np.array([8, 8]), tick)
    assert v["bar_hits"] == 8 and not good.any()
    v, _, _, good = summarize(q, q, np.array([8, 8]), tick)
    assert v["complete"] == 2 and good.all()
    x = q[:, :1]
    v, _, _, good = summarize(x, x, np.array([1, 2]), tick)
    assert v["self_hits"] == v["first_hits"] == v["complete"] == 1


def test_signals_from_every_independent_cut():
    m, q, tick, _ = sample()
    calls = []

    def cuts(net, x, s, device):
        calls.append(x.shape[1])
        np.testing.assert_array_equal(x, q[:, : x.shape[1]])
        return states(net, x, s, device)

    every_prefix(m, q, tick, 1.0, "cpu", None, cuts, prices)
    assert calls == list(range(1, 9))
