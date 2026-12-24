import itertools
import torch
from src.model import Model, path, N, D, WIDTH
from src.tape import walk, questions, quartet, response, scale, TRAIN
from src.run import losses, audit, calibrate

torch.set_num_threads(1)


def test_adjoint_and_read_only():
    torch.manual_seed(21)
    m = Model()
    mats = m.joint.matrices()
    x = torch.randn(4, N, D)
    z = torch.randn(4, WIDTH - 3)
    a = m.joint.pack(x, mats)
    b = m.joint.unpack(z, mats)
    torch.testing.assert_close((x * b).sum(), (a * z).sum(), atol=3e-5, rtol=1e-5)
    torch.testing.assert_close(m.joint.pack(b, mats), z, atol=5e-6, rtol=1e-5)
    x = walk(6, torch.Generator().manual_seed(1))
    s = scale(x)
    a = m.record(x / s[:, None, None], s)
    y = m.restore(a)
    assert (y[:, 0, 0] == 0).all()
    torch.testing.assert_close(y[0], m.restore(a[:1])[0], rtol=5e-5, atol=5e-5)
    with torch.no_grad():
        for g in (m.encoder, m.start, m.aux):
            for p in g.parameters():
                p.fill_(float("nan"))
    torch.testing.assert_close(y, m.restore(a), atol=0, rtol=0)


def test_no_observed_price_in_reader_and_aux_gradient():
    torch.manual_seed(176)
    m = Model()
    q = quartet(4, torch.Generator().manual_seed(9))
    q = q / scale(q)[..., None, None]
    p, s, i, c = losses(m, q, questions(q, TRAIN), 0.1, 0.2)
    en, dec, h = m.groups()
    assert len(set(en + dec + h)) == len(en + dec + h) == len(list(m.parameters()))
    assert all(
        x is None for x in torch.autograd.grad(s + i, dec, allow_unused=True, retain_graph=True)
    )
    assert all(x is None for x in torch.autograd.grad(i, h, allow_unused=True, retain_graph=True))
    g = audit(m, p, i, c, questions(q, TRAIN), en)
    (p + s + 0.2 * i).backward()
    for w, gp, gs, gi in zip(en, *g):
        torch.testing.assert_close(w.grad, gp + 0.1 * gs + 0.2 * gi, atol=1e-5, rtol=1e-4)
    assert calibrate([(4.0, 2.0, 1.0, 0.0)])["levels"] == (0.5, 0.0)


def test_path_double_difference():
    torch.manual_seed(474)
    m = Model()
    x = torch.randn(1, 1, N, N, dtype=torch.float64)
    z = path(x, m.inside)[0, 0]
    s = x[0, 0]
    for j, i in itertools.product(range(N), repeat=2):
        k = list(range(min(i, j) + 1, max(i, j)))
        t = torch.softmax(s[j, k], 0) @ (s[j, k] - s[j, i] - s[k, k] + s[k, i])
        torch.testing.assert_close(t, z[j, i], atol=1e-12, rtol=0)


def test_joint_and_questions():
    for unseen in (False, True):
        x = quartet(128, torch.Generator().manual_seed(812), unseen)
        assert (x[..., 1] >= x[..., 0]).all() and (x[..., 1] >= x[..., 3]).all()
        assert (x[..., 2] <= x[..., 0]).all() and (x[..., 2] <= x[..., 3]).all()
        assert torch.equal(scale(x), scale(x)[:, :1].expand(-1, 4))
        assert response(x).abs().max() == 0
        assert response(questions(x, TRAIN)).abs().max() > 0
        y = x[0, 0]
        target = []
        for left, r in TRAIN:
            u, v = y[left:r, 1].tolist(), y[left:r, 2].tolist()
            target.extend(
                [
                    max(u),
                    min(v),
                    max(u[j] - v[i] for i, j in itertools.combinations(range(len(u)), 2)),
                    max(u[i] - v[j] for i, j in itertools.combinations(range(len(u)), 2)),
                ]
            )
        assert questions(y, TRAIN).tolist() == target


def test_one_sided_ceiling():
    from src.run import combine

    for limited in (False, True):
        for v in (0.0, 0.01, 10.0):
            x = torch.tensor([1.0, 2.0], requires_grad=True)
            y = torch.tensor(3.0, requires_grad=True)
            z = torch.tensor(5.0, requires_grad=True)
            t, p, a = combine(x[0] + 2 * y, v * x[1] + 3 * z, [x], [y], limited)
            expected = min(0.25, v) if limited else v
            torch.testing.assert_close(x.grad, torch.tensor([1.0, expected]))
            assert y.grad == 2 and z.grad == 3 and abs(a * t - expected) < 1e-6 and p == 1
