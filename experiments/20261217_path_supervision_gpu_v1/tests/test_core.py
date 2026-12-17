import numpy as np
import torch
import pytest
from src.identity import CFG
from src.temporal import Temporal, center, targets, windows, path_losses
from src.lift import reflection, make_views
from src.relative import relative, restore
from src.train import (
    Trial,
    ARMS,
    payload,
    terms,
    weights,
    fingerprint,
    checkpoint,
    resume,
    extension,
    initialized,
)
from src.evaluate import roundtrip, phase_addresses, decide, local_hit
from src.panel import TASKS, slots, local_panel, labels
from src.data import DT

CPU = torch.device("cpu")
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)


def sample(k, n=3, length=513):
    rng = np.random.default_rng(k)
    c = 10000 + rng.normal(size=(n, length)).cumsum(1)
    o = c + rng.normal(size=c.shape)
    return np.round(
        np.stack(
            [
                o,
                np.maximum(o, c) + rng.random(c.shape),
                np.minimum(o, c) - rng.random(c.shape),
                c,
            ],
            -1,
        ),
        4,
    )


def test_relative_lattice_and_seam():
    q = sample(917)
    x = relative(q[:, 1:])
    assert (x[:, 0, 0] == 0).all()
    raw = restore(x, q[:, 1, 0])
    np.testing.assert_allclose(raw, q[:, 1:], rtol=0, atol=1e-8)
    np.testing.assert_allclose(
        x[:, :, 0] + x[:, :, 1],
        np.diff(np.log(q[:, 1:, 3]), axis=1, prepend=np.log(q[:, 1:2, 0])) * 1e4,
        atol=1e-9,
    )
    q[0, 0] = 2.0
    assert np.array_equal(x, relative(q[:, 1:]))


def test_sliding_all_addresses_and_old_formula():
    q = sample(82, length=527)
    truth = []
    for i in range(16):
        x = torch.from_numpy(relative(q[:, i : i + 512]))
        b, c = targets(x)
        assert c.shape == (3, 497, 16) and b.shape == (3, 32, 16)
        truth.append(c[:, 173 - i])
        p = torch.from_numpy(np.log(q[:, i : i + 512, 3]) * 1e4)
        u = torch.stack([p[:, j : j + 16] for j in range(497)], 1)
        torch.testing.assert_close(c, center(u).asinh(), rtol=0, atol=1e-9)
        r = x[:, :, :2].sum(-1).view(3, 32, 16)
        v = r.cumsum(-1)
        expected = center(
            (v - v[:, :, -1:] * torch.arange(1, 17, dtype=torch.double) / 16).asinh()
        )
        torch.testing.assert_close(b, expected)
    for answer in truth:
        torch.testing.assert_close(answer, truth[0], rtol=0, atol=1e-10)


def test_gradient_equal_overlapping_windows():
    h = torch.randn(2, 512, dtype=torch.double, requires_grad=True)
    g = torch.autograd.grad(windows(h).sum(), h)[0]
    assert g[0, 0] == g[0, -1] == 1 and (g[:, 15:497] == 16).all()
    z = torch.randn(2, 2048, dtype=torch.double, requires_grad=True)
    p = targets(torch.randn(2, 512, 4, dtype=torch.double))
    for loss in path_losses(z, *p):
        grad = torch.autograd.grad(loss, z, retain_graph=True)[0].view(2, 512, 4)
        assert (grad[..., :2] == 0).all() and (grad[..., 2] == -grad[..., 3]).all()


def test_local_heads_and_reversibility():
    t = Temporal()
    v = torch.zeros(2, 512, 32, dtype=torch.double)
    w = v.clone()
    w[0, 225, 25] = 1
    out = t.attention(v, v, w)
    assert (out != 0).sum() == 16 and torch.all(out[0, 224:240, 25] == 1 / 16)
    m = extension(initialized(42, CPU), 42).memory
    p = sample(282)[:, 1:]
    z, _, _, _ = roundtrip(m, p)
    x = torch.from_numpy(relative(p))
    torch.testing.assert_close(
        m(reflection(x)), reflection(torch.from_numpy(z)), atol=1e-10, rtol=0
    )
    torch.testing.assert_close(
        m(x).view(3, 512, 4)[..., 2:].sum(-1),
        m.base(x).view(3, 512, 4)[..., 2:].sum(-1),
    )
    assert sum(a.numel() for a in m.base.parameters()) == 24352


def test_no_visible_mask_dependency():
    x = torch.randn(3, 512, 4)
    choice = torch.arange(64) % 2
    share = torch.zeros(64, dtype=torch.bool)
    a, b, i, j = make_views(x, choice, share)
    assert (i ^ j).all() and i.sum() == j.sum() == 256
    assert (a[:, ::4, 0] == 0).all() and (b[:, ::4, 0] == 0).all()
    x[:, ~i] = 100
    assert torch.equal(a, make_views(x, choice, share)[0])


def test_pair_gradients_and_restart(tmp_path, monkeypatch):
    monkeypatch.setitem(CFG, "batch", 3)
    t = Trial(42, CPU, 1, 2)
    t.advance(sample(1))
    batch, h = payload(sample(2), 1, CPU)
    assert h == payload(sample(2), 1, CPU)[1] and h != payload(sample(2), 2, CPU)[1]
    t.calibrate([batch])
    assert len(set(t.shared["initial"].values())) == 1
    assert len(
        {p.data_ptr() for m in t.models.values() for p in m.parameters()}
    ) == sum(len(list(m.parameters())) for m in t.models.values())

    def grad(a):
        m = t.models[a]
        v = terms(m, batch, True)
        w = v.new_tensor(weights(a, t.scale))
        anchor = m.memory.extra.qk.weight
        g = torch.autograd.grad(v @ w, anchor, retain_graph=True)[0]
        extra = torch.autograd.grad(v[-2:] @ w[-2:], anchor)[0]
        return g, extra

    g, e = grad("A")
    assert e.norm() == 0
    for a in ["B", "C"]:
        v, extra = grad(a)
        torch.testing.assert_close(v - g, extra, atol=1e-11, rtol=1e-9)
        assert extra.norm() > 0
    t.advance(sample(2))
    checkpoint(t, tmp_path, "id")
    u = Trial(42, CPU, 1, 2)
    resume(u, tmp_path, "id")
    for trial in (u, t):
        trial.advance(sample(3))
        trial.verify()
    assert t.logs == u.logs and t.audits == u.audits
    assert len({fingerprint(m) for m in t.models.values()}) == 3
    for a in ARMS:
        assert fingerprint(u.models[a]) == fingerprint(t.models[a])
    with pytest.raises(ValueError):
        resume(Trial(43, CPU, 1, 2), tmp_path, "id")
    with pytest.raises(ValueError):
        t.advance(sample(4))


def test_rolling_same_physical_address():
    p = dict(
        order=np.array([[99, 0, 1, 2, 31, 47, 495, 1]]),
        dev_start=np.array([15, 542, 1069]),
    )
    st, off = phase_addresses(p)
    assert np.all(st + off == np.array([31, 527 + 47, 1054 + 495])[None, :, None])
    assert (off % 16 == np.arange(16)).all() and (off + 16 <= 512).all()
    assert (local_hit(np.ones((1, 3, 16, 16)), np.array([1])) == 0.5).all()


def test_truth():
    bars = np.empty(120 * 527, dtype=DT)
    bars["m"] = np.arange(len(bars))
    bars["x"][:, :4] = sample(4, 120, 527).reshape(-1, 4)
    rows = [(str(i % 4), 0, 527 * i, 527 * i, 527 * i + 526) for i in range(120)]
    table = local_panel(bars, rows)
    assert len(table) > 5 and np.unique(table[:, 1:4]).size == len(table) * 3
    assert len(slots(bars, rows)) == 120
    for _, q, a, b, *_ in table:
        assert (
            rows[q][4] < min(rows[a][3], rows[b][3])
            and rows[q][0] != rows[a][0] == rows[b][0]
        )
    p = sample(504, 3, 512)
    assert labels(p).shape == (3, 7)


def test_decision_requires_both_seeds_and_retention():
    n = 60
    block = np.repeat(np.arange(20), 3)
    panels = {
        k: np.column_stack([block] * 8)
        for k in ["order", *("dev_" + name for name in TASKS)]
    }

    def row(x):
        return dict(local=np.full((n, 16), x), **{name: np.ones(n) for name in TASKS})

    inputs = {k: {a: row(float(a == "C")) for a in ARMS} for k in ("42", "43")}
    controls = ({"close": row(0)["local"]}, {k: np.ones(n) for k in TASKS})
    assert decide(inputs, controls, panels)["scope"] == "path_transfer_for_research"
    inputs["43"]["C"]["direction"] *= 0
    assert decide(inputs, controls, panels)["scope"] == "close_recipe"


def test_fixed_teacher_matches_training_operator():
    from src.evaluate import fixed_local

    p = sample(7491, 3, 527)
    starts = np.arange(3) * 527
    bank = np.empty(3 * 527, dtype=DT)
    offsets = np.array([31, 47, 495])
    for i in range(3):
        off = offsets[i]
        p[i, off + (13 if i == 2 else 1), 1] = 11000
        p[i, off + (1 if i == 2 else 13), 2] = 9000
    bank["x"][:, :4] = p.reshape(-1, 4)
    panels = dict(order=np.array([[0, 0, 1, 2, *offsets, 0]]), dev_start=starts + 15)
    fixed = fixed_local(panels, bank)
    arr = []
    for phase in range(16):
        x = torch.from_numpy(relative(p[:, 15 - phase : 527 - phase]))
        b, _ = targets(x)
        arr.append(
            b.reshape(3, 512).numpy()[
                np.arange(3)[:, None], offsets[:, None] - 15 + phase + np.arange(16)
            ]
        )
    a = np.stack(arr, axis=1)
    np.testing.assert_array_equal(
        local_hit(a[None], np.array([0])), fixed["block_target"]
    )


def test_interrupted_parent(tmp_path, monkeypatch):
    monkeypatch.setitem(CFG, "batch", 3)
    t = Trial(43, CPU, 2, 2)
    t.advance(sample(1))
    checkpoint(t, tmp_path, "parent")
    u = Trial(43, CPU, 2, 2)
    resume(u, tmp_path, "parent")
    for m in (t, u):
        m.advance(sample(2))
        m.calibrate([payload(sample(4), 2, CPU)[0]])
        m.verify()
    assert t.shared == u.shared and t.scale == u.scale
    checkpoint(u, tmp_path, "parent")
    u.advance(sample(4))
    checkpoint(u, tmp_path, "parent")
    assert (tmp_path / "step-2.pt").exists() and (tmp_path / "step-3.pt").exists()
    with (tmp_path / "step-3.pt").open("ab") as stream:
        stream.write(b"bad")
    with pytest.raises(ValueError):
        resume(Trial(43, CPU, 2, 2), tmp_path, "parent")
