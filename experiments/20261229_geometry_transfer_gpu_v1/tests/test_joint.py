"""End-to-end negative, positive, absence-of-signal, grouping and custody checks."""

import io
from types import SimpleNamespace
import numpy as np
import pytest
import torch

from src import geometry as geo
from src.interaction import axes, perspective, margins
from src.judgement import Sampling, direct, conclusion, joints
from src.stream import cosine, verify_price, compact, segment
from src.data import Windows
from src.identity import CFG
import src.interaction as interact
import src.stream as stream


def test_cross_product_axis_and_null():
    vec = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
    p = np.array(["a", "b"])
    # Reverse every switch response. Signed reference fails, joint axis remains.
    m = axes(vec, -vec, p, p)
    np.testing.assert_array_equal(m, [[1, 0, 0, 0, 1, 1]] * 2)
    all_same = vec[:2].repeat(2, 1)
    assert (axes(all_same, all_same, p, p)[:, 4] == 0).all()
    x = torch.cat((torch.eye(2), torch.zeros(2, 2)))
    assert not axes(x, x, p, p)[:, 4].any()
    with pytest.raises(ValueError):
        axes(x, x, p, np.array(["a", "c", "d"]))
    with pytest.raises(ValueError):
        axes(x, x, p[:1].repeat(2), p)


def test_temporal_overlap_cannot_enter_gallery():
    a = dict(calendar=(np.array(["a"] * 10), np.arange(10), np.arange(10) + 512))
    b = dict(calendar=(np.array(["b"]), np.array([500]), np.array([1011])))
    with pytest.raises(AssertionError):
        geo.bank(a, b)
    with pytest.raises(AssertionError):
        perspective(
            SimpleNamespace(
                rows={"write": [("a", "x", 0), ("a", "x", 1)]},
                tape=np.arange(1000).reshape(-1, 1),
            ),
            SimpleNamespace(
                span=96, side=1, product=np.array(["b"]), count=1, idx=np.array([255])
            ),
        )


def test_mixed_margin_ignores_metadata(monkeypatch):
    q = np.random.default_rng(35).normal(size=(4, 4, 4096))
    t = np.zeros((2048, 5))
    pairs = np.array([[0, 512], [1024, 1536]])
    candidates = q[:, 0].copy()
    monkeypatch.setattr(interact, "encode_batch", lambda net, x: candidates)
    m = margins(None, t, pairs, q)
    q[:, :, :3] = 1e4
    candidates[:, :3] = 1e5
    np.testing.assert_allclose(m, margins(None, t, pairs, q))
    np.testing.assert_allclose(m[:, 4], m[:, 1] - m[:, 0] - m[:, 3] + m[:, 2])
    assert (m[:, 5] <= 1).all()


def test_fp64_angles_and_unrelated_candidates():
    rng = np.random.default_rng(5)
    a = rng.normal(size=(7, 4093)).astype("f4")
    b = rng.normal(size=(21, 4093)).astype("f4")
    ix = rng.integers(len(b), size=(len(a), 8))
    a[0] = 0
    b[2] = 0
    raw = cosine(torch.from_numpy(a), torch.from_numpy(b), ix)
    assert not raw[0].any()
    np.testing.assert_allclose(
        raw, geo.match(np.vstack([b, a]), ix, cosine=True), atol=1e-12
    )
    for slots in (np.array([2, 4, 6]), np.array([5, 3, 1, 0])):
        old, local = compact(ix, slots)
        np.testing.assert_allclose(
            raw[slots],
            cosine(torch.tensor(a[slots]), torch.tensor(b[old]), local),
            atol=1e-12,
        )


def test_no_decoded_vote_or_hidden_bypass(monkeypatch):
    rng = np.random.default_rng(43)
    price = np.ones((16, 512, 4))
    w = Windows(np.array(["a"] * 16), None, np.arange(16), price, np.ones(16))
    ids = np.tile(np.arange(8), (16, 1))
    z = rng.normal(size=(16, 4096)).astype("f4")
    h = torch.randn(16, 32)
    monkeypatch.setattr(stream, "capture", lambda net, p: (z, h))
    monkeypatch.setattr(stream, "device", lambda net: torch.device("cpu"))
    # Small synthetic hidden table for this isolated test only.
    h = h[:, :1].expand(16, 512 * 512)
    monkeypatch.setattr(stream, "decode", lambda net, records: price)
    a = segment(None, None, price, w, ids, {}, {})
    z[:, :3] += 200
    h = torch.zeros_like(h)
    monkeypatch.setattr(stream, "decode", lambda net, records: price * 9)
    b = segment(None, None, price, w, ids, {}, {})
    assert a["price_mae_bp"][0] != b["price_mae_bp"][0]
    assert (a["sim_hidden"] != b["sim_hidden"]).any()
    for k in ("sim_trained", "sim_initial"):
        np.testing.assert_array_equal(a[k], b[k])


def test_price_replay_rejects_swaps_or_drift():
    p = SimpleNamespace(rows={"dev": [("a", "x", 101), ("b", "x", 102)]})
    w = Windows(None, None, np.array([1, 1]), None, np.ones(2))

    def archive(ids):
        buf = io.BytesIO()
        np.savez(
            buf,
            ids=ids,
            blocks=[0, 0],
            ticks=w.tick,
            mae=np.zeros((2, 3)),
            per=np.ones((2, 5)),
        )
        return buf.getvalue()

    d = {f"price_{k}": np.zeros(2) for k in ["mae_bp", "old_bp", "recent_bp"]}
    d.update(price_half_bp=np.ones(2), price_far_half_bp=np.ones(2))
    verify_price(p, w, d, archive([101, 102]))
    with pytest.raises(AssertionError):
        verify_price(p, w, d, archive([102, 101]))
    d["price_far_half_bp"][0] -= 1 / 256
    with pytest.raises(ValueError):
        verify_price(p, w, d, archive([101, 102]))


def test_paired_credit_and_no_b_vote():
    y = np.array([[1.0, -1.0, 0.0, 1.0]])
    r = joints(np.array([[1, 1, 1, 0]]), np.array([[-1, -1, -1, 1]]), y)
    assert r["net"] == -0.125 and r["added"] == 0.25 and r["lost"] == 0.375
    score = np.tile(np.arange(8, dtype=float), (80, 1))
    orders = {key: geo.rank(-score) for key in geo.BASES}
    target = geo.rank(score)
    samp = Sampling(np.repeat(np.arange(20), 4), np.tile(np.arange(8), 10))
    book = (
        {str(k): target for k in range(9)},
        target,
        orders,
        samp,
        {"group": np.ones((len(score), 1), bool)},
    )
    inputs = {"sim_" + k: (-score if "initial" in k else score) for k in geo.NETWORKS}
    ok = direct(book, inputs, True)
    assert ok["passed"] and ok["alpha"] == 0.05 / 16
    assert ok["write"]["difference"]["mean"] == 0
    no = direct(book, inputs, False)
    assert not no["passed"]
    # Trained equals initial. It cannot receive credit even when perfect.
    inputs["sim_initial"] = score
    failed = direct(book, inputs, True)
    assert not failed["passed"] and failed["contrasts"]["initial"]["mean"] == 0
    a, b, c = CFG["arms"]
    ballot = {k: dict(direct=ok) for k in (a, b, c)}
    assert (
        conclusion({"passed": True}, ballot)
        == "replicated_average_gain_with_subgroup_support"
    )
    ballot[a]["direct"] = failed
    assert conclusion({"passed": True}, ballot) == "no_replicated_average_claim"


def test_unequal_blocks_weight_queries_not_pairs():
    s = Sampling(np.array([0, 1, 1, 1]), np.array([1, 1, 1, 2]))
    r = s.stats(np.array([1.0, 0.0, 0.0, 0.0]))
    assert r["mean"] == 0.25 and r["by_product"] == pytest.approx(1 / 6)
    assert (
        r["omit_min"] == 0
        and r["omit_max"] == 1
        and r["lower"] == 0
        and r["upper"] == 1
    )
