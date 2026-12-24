"""Boundary and information-flow checks. No study scores, weights or real data."""

import torch
import pytest
from src.check import group, compare, summary, isolate, skill
from src.data import scenes, stream, hide
from src.identity import CFG
from src.readout import calibrate, quote
from src.study import digest
from src.update import Writer, body, activate, losses, record, opposite


def mock():
    torch.manual_seed(816)
    z = torch.randn(8, 4096)
    z[:, :3] = torch.tensor([128.0, 100.0, 1.0])
    z[:, 1024:] = 0
    x = torch.randn(8, 128, 4)
    x[:, 0, 0] = 0
    return z, calibrate(z, x), x


def test_hidden_never_affects_levels():
    a = torch.randn(4, 32)
    t = torch.randn(4, 32, 2).abs()
    m = torch.rand_like(a) > 0.6
    b, u = a.clone(), t.clone()
    b[m] = 1e6
    u[m] = 4e6
    assert torch.equal(hide(a, t, m), hide(b, u, m))
    assert torch.equal(body(hide(a, t, m))[m], torch.zeros_like(a[m]))


@pytest.mark.parametrize(
    "kind,n", [("check", 128), ("long", 512), ("change", 512), ("null", 512)]
)
def test_four_versions_and_purity(kind, n):
    x, r, m, t = scenes(stream(18), 5, n, kind)
    assert m.shape == (20, n) and (m.sum(1) == n // 4).all()
    assert not (opposite(m) & m).any()
    assert (body(r) == body(x).masked_fill(m, 0)).all()
    assert (body(r).reshape(20, 4, -1).sum(2) == 0).all()
    assert (body(x).reshape(20, 4, -1).sum(2) == 0).all()
    assert torch.equal(x[0::4, : n // 2], x[1::4, : n // 2])
    assert torch.equal(x[0::4, n // 2 :], x[2::4, n // 2 :])
    assert torch.equal(t, torch.tensor([1.0, -1, -1, 1]).repeat(5))
    assert (x[:, :, 1] >= torch.maximum(x[:, :, 0], x[:, :, 3])).all()


def test_storage_and_same_initial_function():
    z, w, x = mock()
    h = torch.zeros_like(x[:, :, 0], dtype=torch.bool)
    names = set()
    for k in CFG["methods"]:
        torch.manual_seed(137)
        model = Writer(k)
        names.add(digest(model))
        assert sum(p.numel() for p in model.parameters()) == 2496
        result = record(model(z, h, w))
        assert torch.equal(result, z) and result.data_ptr() != z.data_ptr()
    assert len(names) == 1


def test_activation_is_only_rewiring():
    u = torch.tensor([[0.0, 2.0, 3.0, -1.0]])
    assert torch.allclose(activate(u, "ordinary"), torch.nn.functional.silu(u))
    assert torch.allclose(activate(u, "cross"), u * u[:, [1, 0, 3, 2]].sigmoid())
    assert not torch.equal(activate(u, "cross"), activate(u, "ordinary"))


def test_no_sample_leakage_normal_execution():
    z, w, x = mock()
    h = torch.zeros_like(x[:, :, 0], dtype=torch.bool)
    m = Writer("cross")
    torch.nn.init.normal_(m.out.weight)
    u = m(z, h, w)
    z[1:, 3:1024] *= -10
    v = m(z, h, w)
    assert torch.equal(u[0], v[0])
    assert torch.equal(u[:, :3], z[:, :3]) and not u[:, 1024:].any()
    with pytest.raises(AssertionError):
        m(z, h, w, swap=True)


def test_gradient_support_and_null_direction():
    z, w, x = mock()
    hidden = torch.zeros_like(x[:, :, 0], dtype=torch.bool)
    hidden[:, 2:5] = True
    m = Writer("ordinary")
    torch.nn.init.normal_(m.out.weight)
    saved = m(z, hidden, w)
    assert record(saved).shape == z.shape
    a, b = losses(m, w, x, z, z, hidden)
    for loss in (a, b):
        g = torch.autograd.grad(loss, list(m.parameters()))
        assert all(torch.isfinite(u).all() and u.norm() > 0 for u in g)
    v, e, e0 = isolate(z, saved, w)
    assert e > e0 > 0
    torch.testing.assert_close(quote(z, w), quote(v, w), rtol=1e-5, atol=1e-5)


def test_metrics():
    z, _, _ = mock()
    assert summary(z).shape == (8, 17)
    v = torch.tensor([1.0, 1, -1, -1]).repeat(2)
    assert group(v, v).all() and not group(v, torch.ones(8)).any()
    mask = torch.ones(8, 2, dtype=torch.bool)
    assert skill(mask.float(), mask.float(), mask).tolist() == [1.0, 1.0]
    assert compare(torch.ones(5), torch.zeros(5))["interval"] == [1.0, 1.0]


def test_controls_match_after_nonzero_updates():
    z, w, x = mock()
    no = torch.zeros_like(x[:, :, 0], dtype=torch.bool)
    for k in ["ordinary", "cross"]:
        m = Writer(k)
        torch.nn.init.normal_(m.out.weight)
        twin = Writer(k + "_detach")
        twin.load_state_dict(m.state_dict())
        assert torch.equal(twin(z, no, w), m(z, no, w))


def test_paired_paths_with_mock_inputs(monkeypatch):
    # Only exercise tensor interfaces. No study model, data bank or metrics retained.
    from src import check

    z, w, x = mock()

    def blank(_p, x):
        b, n, _ = x.shape
        a = torch.zeros(b, 4096)
        a[:, :3] = torch.tensor([float(n), 100.0, 1.0])
        return a

    monkeypatch.setattr(check, "encode", blank)
    monkeypatch.setitem(CFG, "examples", 4)
    monkeypatch.setitem(CFG, "calibration", 16)
    monkeypatch.setitem(CFG, "resamples", 20)
    out, coefs = check.evaluate(None, {k: Writer(k) for k in CFG["methods"]}, w, 101)
    assert len(coefs) == 12
    assert not check.judge(out)["extra_gate"]
