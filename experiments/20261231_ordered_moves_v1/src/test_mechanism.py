import numpy as np
import torch
from contrast import law, walk, log_path, OMEGA, score, contrast, triple, LAGS, edit
from trial import (
    torch_law,
    settings,
    target,
    Couple,
    update,
    basic,
    basis,
    Screen,
    CONTENT,
    measure,
    STEPS,
)
from paths import tape
from decision import decide
import decision
from base import save, sha
from market import report

torch.set_num_threads(1)


def test_contrast_manual():
    c = log_path(tape(5, 1001).numpy())[..., 3]
    v = law(c)
    for k in ("J", "M", "C"):
        np.testing.assert_allclose(v[k], torch_law(torch.from_numpy(c), k), atol=1e-12)
    for i, d in enumerate(LAGS):
        y = (c[0, d:] - c[0, :-d]) / np.sqrt(d)
        a, b = y[:-d], y[d:]
        for j, (s, t) in enumerate(OMEGA.T):
            cases = np.exp(1j * (s * a[:, None] + t * b[None, :]))
            value = cases.diagonal().mean() - cases.mean()
            np.testing.assert_allclose(
                [value.real, value.imag], v["C"][0, i, [j, j + 12]], atol=1e-12
            )


def test_triplets_independent():
    x = walk(3, 1100)
    a = triple(x, [2])[0]
    m = x[0, :, 1] + x[0, :, 2]
    r = np.sign(m[2:] - m[:-2])
    for j, mode in enumerate([1, -1]):
        f = lambda x, y, z: (x != 0 and x == mode * y and y == mode * z)
        u, v, w = r[:-4], r[2:-2], r[4:]
        z = np.mean([f(*s) for s in zip(u, v, w)]) - np.mean(
            [f(i, k, l) for i in u for k in v for l in w]
        )
        np.testing.assert_allclose(a[j], z, atol=1e-12)


def test_no_pair_shortcut():
    a = np.array([[1.0, 2], [0, 2], [3, 2], [4.0, 0.0]])
    assert contrast(a)[0] == -1
    assert score(a, np.array([-1.0]))[0] == 1.0
    assert score(a, np.array([0.0]))[0] == -1
    assert score(a * 0, np.array([1.0]))[0] == 0.5
    assert np.allclose(contrast(a + 15), contrast(a))
    v = law(np.zeros((8, 32)))
    assert not v["C"].any()


def test_edit():
    x = walk(96, 120)
    y = edit(x)
    assert np.array_equal(
        np.sort(x[:, :, 3] - x[:, :, 0]), np.sort(y[:, :, 3] - y[:, :, 0])
    )
    assert np.all(np.abs(y[:, :, 3] - y[:, :, 0]) == 4)
    assert np.array_equal(y[:, 1:, 0], y[:, :-1, 3])
    assert np.array_equal(x[:, 16:], y[:, 16:])
    assert all(np.array_equal(x[i::4], y[i::4]) for i in (1, 2, 3))
    np.testing.assert_allclose(triple(x), triple(2 * x + 37))


def test_grad_and_inverse():
    torch.manual_seed(1432)
    n = Screen().requires_grad_(False)
    mat = n.joint.matrices()
    h = n.joint.unpack(torch.eye(CONTENT), mat)
    t = tape(128, 111)
    c, x = basic(t, n, mat)
    for mode in ("P", "J", "C", "M"):
        w = Couple(*basis(h, (c, x)), c)
        b = w.frame()
        assert torch.equal(c, w.encode(c, b, mode))
        opt = torch.optim.AdamW(
            [
                dict(params=[w.directions]),
                dict(params=[*w.pair.parameters(), *w.fuse.parameters()]),
            ]
        )
        for i in (1, 2):
            update(w, c, x, mode, settings(t), opt, i)
        b = w.frame()
        z = w.encode(c, b, mode)
        p = w.read(z, b)
        assert (w.pair[0].weight.grad is None) == (mode == "P")
        assert all(p.grad is None for p in n.parameters())
        assert torch.equal(z, c) == (mode == "P")
        torch.testing.assert_close(w.decode(z, b, mode), c, atol=3.0e-5, rtol=1.0e-5)
        torch.testing.assert_close(c @ w.u, z @ w.u, atol=2.0e-5, rtol=1.0e-5)
        expected = (c - w.center) / w.rho
        torch.testing.assert_close(
            z.sub(w.center).square().sum(1) / w.rho**2,
            p.square().sum(1)
            + expected.square().sum(1)
            - (expected @ b).square().sum(1),
        )
        assert torch.isfinite(target(settings(t), mode, x)).all()
        assert len(measure(n, mat, w, mode, settings(t), t, True)["new_sign"]) == 32


def test_market():
    rows = []
    x = np.tile(np.array([100, 102, 98, 101]), (512, 1))
    x[1::2, -1] = 99
    for i in range(24):
        a = np.column_stack([np.arange(512) + 520 * i, x])
        rows.append((a, 520 * i + 511, i % 3))
    st = {
        k: (np.zeros_like(a[0]), np.ones_like(a[0]))
        for k, a in law(x[None, :, 3], [1, 2, 4, 8, 16, 32]).items()
    }
    for v in report(rows, st).values():
        assert v["used"] >= 4 and v["used"] <= 24


def test_merge_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(decision, "ROOT", tmp_path)
    save(tmp_path / "release.json", {"files": {}})
    h = sha(tmp_path / "release.json")
    rows = dict(
        scores={k: [0.5] * 300 for k in ("prices", "M", "C")},
        block=[i % 20 for i in range(300)],
    )
    save(
        tmp_path / "market.json",
        dict(
            release=h,
            panels={
                k: {t: rows for t in ["all", "repeat"]} for k in ["later", "other"]
            },
        ),
    )
    (tmp_path / "configs").mkdir()
    save(
        tmp_path / "configs/parents.json",
        {str(s): dict(checkpoint="p") for s in (873, 874)},
    )
    for s in (873, 874):
        for a in ("P", "M", "J", "C"):
            r = dict(maxima=[0.0] * 3, averages=[1, 1], orth=0.0, frame=0.0)
            table = {
                k: [0.5] * 4096
                for k in ["linear", "record", "prices", "increments", "C"]
            }
            g = dict(r, same=table, new=table, new_sign=[1] * 4096, inputs="q")
            save(
                tmp_path / f"{s}-{a}.json",
                dict(
                    arm=a,
                    seed=s,
                    release=h,
                    parent="p",
                    parameters=[5, 9],
                    init="i",
                    identity="j",
                    curve={str(i): r for i in STEPS},
                    scores={k: g for k in ("ordinary", "equal", "edited")},
                ),
            )
    result = decide(tmp_path)
    assert result["synthetic"][873]["checks"]["precision"] and not result["candidate"]
    save(tmp_path / "checks.json", result)
