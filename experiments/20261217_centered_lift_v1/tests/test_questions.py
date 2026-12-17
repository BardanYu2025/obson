import numpy as np
from src.questions import frames, parts, pick, answer, cosine, mixed
from src.run import evaluate, values
from src.lift import Memory


def test_conflicting_answers():
    rng = np.random.default_rng(10494)
    for kind in (False, True):
        x, y = mixed(rng, kind)
        assert x.shape == (7, 512, 4) and y[0] != y[1]
        assert not x[:, 0, 0].any()
        assert np.isfinite(x).all()


def test_no_test_label_in_fit():
    rng = np.random.default_rng(19)
    labels = rng.integers(6, size=(2, 6))
    bank = rng.normal(size=(3, 6, 6))
    q = rng.normal(size=(3, 8, 6))
    a = answer(q, np.zeros((2, 8), int), bank, labels)[2]
    b = answer(q, np.ones((2, 8), int), bank, labels)[2]
    assert a == b
    truth = np.arange(6)
    m = np.stack([np.eye(6), np.eye(6)[::-1]])
    assert pick(m, truth)[0] == 0 and pick(m, truth[::-1])[0] == 1


def test_geometry():
    x = np.random.default_rng(2431).normal(size=(7, 2048))
    a, b = parts(x)
    np.testing.assert_allclose(x @ x.T, a @ a.T + b @ b.T, rtol=1.0e-10, atol=1.0e-10)
    assert cosine(x).shape == (1, 6)


def test_independent_fixture():
    s = dict(frames(800, 3))
    q = dict(frames(2123, 4))
    results = evaluate(s, q)
    results.update(evaluate(s, q, Memory(True)))
    for v in results.values():
        y = values(v, False)
        assert y.shape == (5, 4)
        assert (y[:2].sum(0) <= 1.0).all()


def test_centered_update():
    import torch
    from src.lift import Screen, reflection, unpack
    from src.synthetic import train_batch
    from src.replay import audit

    torch.manual_seed(92)
    m = Screen("centered")
    old, x, choose, share, noise = train_batch(np.random.default_rng(5123), 5)
    a, b = unpack(torch.asinh(x))
    movement = torch.randn((5, 32, 1, 4), dtype=torch.float64)
    fn = m.memory.f
    changed = (b.reshape(5, 32, 8, 4) + movement).flatten(2)
    torch.testing.assert_close(
        fn.fluctuation(b), fn.fluctuation(changed), rtol=0, atol=1.0e-12
    )
    torch.testing.assert_close(m.memory.inverse(m.memory(x)), x, rtol=0, atol=1.0e-9)
    torch.testing.assert_close(
        m.memory(reflection(x)), reflection(m.memory(x)), rtol=0, atol=1.0e-10
    )
    audit(m, m.losses(old, x, choose, torch.zeros_like(share), noise))


def test_roundtrip_quoted():
    from src.run import quote_check

    v = quote_check(Memory("centered"), dict(frames(7099, 3)))
    assert v["windows"] == 21 and v["changed"] == 0
