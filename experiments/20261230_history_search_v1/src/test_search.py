import base64
import gzip
import numpy as np
import pytest
import search as s


def test_reference():
    rng = np.random.default_rng(78)
    x = rng.integers(5, 800, (10, 512, 4))
    y, z, _ = s.describe(x)
    log = np.log(x) * 1e4
    np.testing.assert_allclose(
        y, s.norm((log - log[:, :1, :1]).reshape(10, -1)), atol=1e-7
    )
    for h in z:
        np.testing.assert_allclose(h.mean(1), 0, atol=1e-12)
    t, _, _ = s.describe(np.ones_like(x))
    assert not t.any()


def test_nested():
    v = np.array([[0, 0.1, 0.4, 0.9, 0.8, 0.55]])
    ids = np.array([[0, 1]])
    a = np.array(["A", "A", "A", "X", "B", "B"])
    y = s.nested(v, ids, a, np.array(["X"]), np.array([1, 1, 1, 1, 0, 1], bool))
    assert [t.item() for t in y[:4]] == [2, 5, 3, 4]
    with pytest.raises(ValueError):
        s.nested(v, ids, a, np.array(["A"]), np.ones(6, bool))
    with pytest.raises(ValueError):
        s.nested(v, ids, a, np.array(["X"]), np.zeros(6, bool))


def test_recompute():
    rng = np.random.default_rng(2)
    v = s.norm(rng.normal(size=(18, 9)))
    g = np.repeat(np.array(["A", "B"]), 8)
    q = np.array(["B", "A"])
    ids = np.array([[0, 1], [8, 9]])
    scores = {k: (v[ids] * v[-2:, None]).sum(-1) for k in [*s.SERIES[:4], "OHLC"]}
    wins, _, n, _, _ = s.search(v, ids, scores, g, q, np.ones(16, bool))
    assert (wins["peer"] == wins["bank"]).all() and (n == 8).all()
    scores["OHLC"] *= 0
    with pytest.raises(ValueError):
        s.search(v, ids, scores, g, q, np.ones(16, bool))


def test_chart():
    for magnitude in (10, 10**8):
        t = np.arange(512 * 5, dtype=np.int64).reshape(512, 5) * magnitude
        c = s.chart(t, ("A", "AA", 0))
        saved = np.frombuffer(gzip.decompress(base64.b64decode(c[-1])), dtype=c[-2])
        np.testing.assert_array_equal(saved.reshape(512, 4) + c[4], t[:, 1:])


def test_balanced_order():
    rng = np.random.default_rng(91)
    x = rng.integers(1, 50, size=(7, 512, 4))
    _, sigs, _ = s.describe(x)
    y = s.metric(sigs, np.array([2, 5]), {"k": [1, 4]})["k"]
    for k, w in enumerate(s.WIDTHS):
        d = np.sign(x[:, w - 1 :: w, 3] - x[:, ::w, 0])
        for j, (q, a) in enumerate([(2, 1), (5, 4)]):
            expected = (np.mean(d[q] * d[a]) - d[q].mean() * d[a].mean()) / 2
            assert abs(y[j, k] - expected) < 1e-12


def test_sample_and_blind():
    g = np.repeat(np.arange(27), 40)
    winners = {k: np.arange(len(g)) + i * len(g) for i, k in enumerate(s.SERIES)}
    deck = s.sample(g, g % 2 == g % 2, winners)
    assert len(deck) == 120 and len(set(d["q"] for d in deck[:108])) == 108
    a = []
    for d in deck:
        if d["repeat"] >= 0:
            assert d["l"] == deck[d["repeat"]]["r"]
        a.append(["R" if d["swap"] else "L", "B", "双图可比较"])
    z = s.count(deck, a)
    assert all(
        m["choice"] == {"X": 27}
        and m["usable_x"] == m["usable_y"] == 27
        and m["repeat_order"] == 3
        for m in z.values()
    )


def test_paired_sample():
    g = np.repeat(np.arange(27), 8)
    v = {k: np.zeros((len(g), 3)) + j for j, k in enumerate(s.SERIES)}
    w = {k: np.arange(len(g)) + j for j, k in enumerate(s.SERIES)}
    z = s.summarize(
        np.arange(len(g)),
        g,
        g,
        g,
        v,
        w,
        {k: n[:, 0] for k, n in v.items()},
        np.ones((len(g), 2)),
    )
    np.testing.assert_allclose(z["contrasts"]["bank"]["interval"], [2, 2])
    assert z["effective"] == 27


def test_seal(tmp_path, monkeypatch):
    monkeypatch.setattr(s, "verify", lambda: "r")
    screen = tmp_path / "blind.html"
    screen.write_text("anonymous")
    s.save(tmp_path / "key.json", dict(release="r", deck=[1], blind=s.sha(screen)))
    s.save(tmp_path / "price.json", {})
    response = tmp_path / "a.json"
    s.save(response, [["L", "N", "两图不同"]])
    s.seal(tmp_path, response)
    response.write_text("[]")
    with pytest.raises(ValueError):
        s.join(tmp_path, response)
