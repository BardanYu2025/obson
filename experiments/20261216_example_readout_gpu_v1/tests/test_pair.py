import hashlib
import numpy as np
import pytest
import torch
from src import encoding as data
from src import objective
from src.panel import fixed_views, canonical
from src.net import Reader
from src.train import Pair, rate, fingerprint
from src.identity import CFG

CPU = torch.device("cpu")
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)


def fake(seed=8, n=96, size=513):
    r = np.random.default_rng(seed)
    s = r.integers(-13, 14, (n, size))
    c = 25000 + s.cumsum(1)
    o = c - s
    return np.stack(
        [
            o,
            np.maximum(o, c) + r.integers(0, 8, c.shape),
            np.minimum(o, c) - r.integers(0, 8, c.shape),
            c,
        ],
        -1,
    )


def batch(i):
    t = np.arange(96) * 1000
    a = data.batch_arrays(fake(i), t, t + 512, i)
    return {k: torch.from_numpy(v) for k, v in a.items()}


def test_chart_feedback():
    x = fake()[:, 1:]
    assert np.array_equal(
        data.values(data.store(x)),
        fixed_views(canonical(x))["feedback422"][:, :, [3, 1, 2]],
    )
    q = np.full((1, 6, 4), 200, dtype="i8")
    q[:, 1:4] += 21
    q[0, 1, 1] += 1
    assert data.values(data.store(q))[0, :, 0].tolist() == [0, 7, 14, 21, 13, 5]
    assert np.array_equal(data.store(x * 20 + 77), data.store(x))
    assert np.array_equal(
        data.decode_inputs(torch.from_numpy(data.store(x))).numpy()[:, :, 0],
        data.values(data.store(x))[:, :, 0],
    )


def test_visible():
    x = fake()[:, 1:] * 17
    for i in data.masks(7):
        y = x.copy()
        y[:, i : i + 64] += 1777
        a, b = data.visible(x, i)
        c, d = data.visible(y, i)
        assert np.array_equal(a, c) and not np.array_equal(b, d)
        assert not np.array_equal(data.store(x), data.store(y))
    t = np.arange(96) * 500
    v = data.batch_arrays(fake(), t, t + 512, 4)["valid"]
    assert v[0, 0] and not v[0, 1] and v[0, 2]


def test_no_future_and_activity():
    price = fake(7, 2)
    altered = price.copy()
    altered[:, 512] += 1777
    assert np.array_equal(data.store(price[:, :512]), data.store(altered[:, :512]))
    altered[:, 0] += 144
    altered[:, 512] -= 1777
    assert np.array_equal(data.store(price[:, 1:]), data.store(altered[:, 1:]))
    net = Reader()
    for n in (1, 2, 3, 64, 106, 511, 512):
        x = torch.from_numpy(data.store(price[:, :n]))
        z, h, a = net.read(x)
        assert z.shape == (2, 256) and torch.isfinite(z).all()
        assert z.half().element_size() * z.size(1) == 512
        torch.testing.assert_close(
            net.prefix[:n, :n] @ a, torch.cumsum(a, 1) - a, atol=1e-5, rtol=1e-4
        )
    x = torch.from_numpy(data.store(price[:, 1:]))
    after = x.clone()
    after[:, 256:] = 0
    assert torch.equal(net.read(x)[1][:, :256], net.read(after)[1][:, :256])


def test_example_indexing():
    # Prototypes use distinct support and query positions, not query labels as inputs.
    x = torch.eye(2, 256)[None, None, :, None].expand(3, 2, 2, 8, 256).clone()
    z = x.reshape(96, 256).requires_grad_()
    assert objective.prototype(z).item() < 0.001
    x[:, 1] = x[:, 1].flip(1)
    assert objective.prototype(x.reshape(96, 256)).item() > 9
    vectors = torch.randn(96, 256, generator=torch.Generator().manual_seed(875))
    t = torch.nn.functional.normalize(vectors, dim=-1).requires_grad_()
    g = torch.autograd.grad(objective.prototype(t), t)[0].reshape(3, 2, 2, 8, 256)
    assert (g.norm(dim=-1) > 0).all()
    assert rate(256) == CFG["lr"] and rate(1) > 0
    with pytest.raises(ValueError):
        rate(4097)


def test_gradient_identity():
    for seed in (42, 43):
        pair = Pair(seed, CPU, 0.5)
        a, b = pair.models
        assert not any(o.state for o in pair.optimizers)
        assert all(
            x.data_ptr() != y.data_ptr() and torch.equal(x, y)
            for x, y in zip(a.parameters(), b.parameters(), strict=True)
        )
        data = batch(seed)
        terms, _, _ = objective.forward(a, data, 0)
        c = objective.total(terms, 0.5, False)
        e = objective.total(terms, 0.5, True)
        assert torch.equal(c, e)
        independent = (
            sum(
                w * t
                for w, t in zip([1.0, 0.5, 0.25, 0.1, 1.0], terms[:5], strict=True)
            )
            / 2.85
        )
        params = tuple(a.parameters())

        def grad(loss):
            raw = torch.autograd.grad(
                loss, params, retain_graph=True, allow_unused=True
            )
            return torch.cat(
                [
                    (torch.zeros_like(p) if g is None else g).flatten()
                    for p, g in zip(params, raw, strict=True)
                ]
            )

        control, exp, expected, extra = map(grad, (c, e, independent, terms[-1]))
        assert extra.norm() > 0
        torch.testing.assert_close(control, expected, atol=1e-7, rtol=1e-5)
        assert ((exp - control) - 0.5 * extra).norm() < 1e-4 * extra.norm()


def test_resume(tmp_path):
    pair = Pair(42, CPU, 0.1)
    table = np.arange(3 * 96).reshape(3, 96)
    marker = hashlib.sha256(table.tobytes()).hexdigest()
    pair.advance(batch(0), audit=True)
    rec = pair.checkpoint(tmp_path, marker, table)
    assert rec["final"][0] != rec["final"][1]
    assert len(pair.audit) == 2
    for item in pair.audit:
        assert min(item["norms"]) > 0 and min(item["z_norms"]) > 0
        assert item["relative_gradient_residual"] < 2e-4
    other = Pair(42, CPU, 0.1)
    with pytest.raises(ValueError):
        other.restore(tmp_path, marker, table + 1)
    with pytest.raises(ValueError):
        Pair(42, CPU, 0.2).restore(tmp_path, marker, table)
    other.restore(tmp_path, marker, table)
    for p in [pair, other]:
        p.advance(batch(1))
        p.verify()
    assert pair.history == other.history
    assert list(map(fingerprint, pair.models)) == list(map(fingerprint, other.models))
    assert pair.step == other.step == 2


def test_full_window_joint_graph():
    pair = Pair(43, CPU, 0.25)
    terms, taps, _ = objective.forward(pair.models[0], batch(5), 5)
    _, _, _, _, report = objective.inspect(pair.models[0], terms, taps)
    assert all(np.isfinite(report["norms"])) and min(report["norms"]) > 0
    assert all(np.isfinite(report["z_norms"])) and min(report["z_norms"]) > 0
    assert taps[-1][0].data_ptr() == taps[0][0][96:].data_ptr()
