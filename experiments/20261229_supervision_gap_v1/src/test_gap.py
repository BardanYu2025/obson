import numpy as np
from gap import notes, corr, interaction, split_code
from order import arms, fact


def test_projection():
    a = np.random.default_rng(678).normal(size=(120, 211))
    g, h = np.arange(120) % 3, np.arange(211) % 3
    z = interaction(a, g, h)
    for v in np.unique(g):
        assert abs(z[g == v].sum(0)).max() < 1e-12
        assert abs(z[:, h == v].sum(1)).max() < 1e-12
    np.testing.assert_allclose(
        interaction(a + g[:, None] * h[None, :], g, h), z, atol=1.0e-12
    )
    np.testing.assert_allclose(np.sum(z**2) + np.sum((a - z) ** 2), np.sum(a**2))


def test_alignment():
    r = np.random.default_rng(12)
    x = r.normal(size=(128, 16, 4))
    f, _ = arms(x, 16)
    u = f["nested"]
    v = (u[:, 0, :, None] * u[:, 1, None, :]).reshape(128, -1)
    i, j = np.arange(128).reshape(2, 2, 32)
    out = notes(f, i, j, {"exact": (v, v)})
    assert all(
        abs(out["exact"][k] - 1) < 1.0e-10
        for k in ["batch", "recombined", "all", "residual"]
    )
    assert 0 <= out["residual_energy"] <= 1 + 1.0e-12
    assert corr(np.ones((4, 32)), np.ones((4, 32))) == 0


def test_unequal():
    rng = np.random.default_rng(184)
    x = rng.normal(size=(2048, 24, 4))
    f, c = arms(x, 24)
    result = split_code(f, c, fact(x, 24), 412, None)
    assert result["pairs"] > 0
