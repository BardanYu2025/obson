import itertools
import numpy as np
import torch
import pytest
from src import writer as wr, questions as qu, prices as pr
from src.data import Windows, triples, quotes
from src.identity import CFG
from src.train import fit, fair, initial, restart, fingerprint, exported, load, params
from src.evaluate import all_scores

torch.set_num_threads(2)


def synthetic(n, seed=8):
    g = np.random.default_rng(seed)
    v = g.integers(-3, 4, (n, 512)).cumsum(1) + 700
    q = np.stack(
        [v, v + g.integers(1, 14, v.shape), v - g.integers(1, 14, v.shape), v], 2
    ).astype(float)
    t = np.arange(n) * 42000
    return Windows(
        np.array(["AP", "rb", "c", "a"] * (n // 4)), t, t + 511, q, np.ones(n)
    )


def test_prices_and_interventions():
    w = synthetic(24)
    edits = pr.interventions(w, 511)
    assert len(edits) == 32
    for key, (rows, ids, pos, field, count, neutral) in edits.items():
        assert (rows[:, :, :, 1] >= rows[:, :, :, 0]).all()
        assert (rows[:, :, :, 2] <= rows[:, :, :, 0]).all()
        np.testing.assert_allclose(
            abs(rows[:, 1, pos, field] - rows[:, 0, pos, field]), count
        )
        if neutral:
            f = rows.reshape(-1, 512, 4)
            _, s, _ = quotes(Windows(None, None, np.arange(len(f)), f, None))
            np.testing.assert_allclose(
                np.ptp(s.numpy().reshape(-1, 4), axis=1), 0, atol=2e-5
            )
    assert pr.compare(w.price, w.price, w.price, w.tick)["passed"]
    broken = w.price.copy()
    broken[:, 0, 2] -= 1
    assert not pr.compare(broken, w.price, w.price, w.tick)["passed"]


def test_cdf_ties_and_held_range():
    q = torch.tensor([[2.0, 4.0, 2.0, 1.0, 9.0]])
    ref = torch.tensor([[2.0, 2.0, 0.0, 6.0]])
    d = q[:, :, None] - ref[:, None, :]
    r, t = wr.position(q, ref)
    torch.testing.assert_close(r, d.double().sign().mean(2))
    torch.testing.assert_close(t, d.double().abs().mean(2))
    w = synthetic(20)
    ids = triples(w)
    assert (w.start[ids[:, 0]] > w.end[ids[:, 1]]).all()
    same = w.take(slice(None))
    same.price = np.roll(w.price, 512, axis=0)
    np.testing.assert_array_equal(triples(same), ids)
    y = qu.labels(w, False)
    same.price = w.price.copy()
    same.price[:, 256:384, :] *= 1.02
    # Truth for the remote rank excludes the middle, even though distance uses global normalization.
    torch.testing.assert_close(y["rank"], qu.labels(same, False)["rank"])


def test_envelope():
    torch.manual_seed(10)
    x = torch.randn(48, 9, dtype=torch.double, requires_grad=True)
    y = torch.randn(48, 24, dtype=torch.double)
    y -= y.mean(0)
    z = x - x.mean(0)
    a, _ = wr.ridge(z, y, 0.001)

    def loss(w):
        return (z @ w - y).square().sum() / len(x) + 0.001 * w.square().sum()

    g1 = torch.autograd.grad(loss(a), x, retain_graph=True)[0]
    g2 = torch.autograd.grad(loss(a.detach()), x)[0]
    torch.testing.assert_close(g1, g2, rtol=1e-9, atol=1e-10)


def test_record_and_rotation():
    z = torch.randn(80, 35)
    layer = wr.Axis(32, 873)
    layer.initialize()
    with torch.no_grad():
        m = (*wr.standardize(z[:, 3:]), layer.matrices())
        new = wr.write_record(z, m)
        saved = torch.from_numpy(new.numpy().copy())
        torch.testing.assert_close(wr.recover_record(saved, m), z, atol=1e-6, rtol=1e-5)
        y = torch.randn(80, 31)

        def probe(a):
            return qu.answer(a, qu.read_fit(a, y)[0])

        torch.testing.assert_close(
            probe(z[:, 3:]),
            probe(wr.write_record(z, m, True)[:, 3:]),
            rtol=1e-5,
            atol=1e-6,
        )
        old = new[:, 3:].clone()
        z[:, :3] *= 900
        assert torch.equal(wr.write_record(z, m)[:, 3:], old)


def test_cross_board_including_partial_correct():
    rng = np.random.default_rng(331)
    t = rng.integers(-1, 2, (24, 8, 8))
    p = rng.normal(size=t.shape)
    got = qu.board_counts(t, p)
    for i in range(len(t)):
        scores = []
        for a, b in itertools.combinations(range(8), 2):
            for c, d in itertools.combinations(range(8), 2):
                v = t[i, [a, a, b, b], [c, d, c, d]]
                if not (abs(v[0]) == 1 and v[0] == v[3] == -v[1] == -v[2]):
                    continue
                good = p[i, [a, a, b, b], [c, d, c, d]] * v > 0
                scores.append([1, good.all(), good[v > 0].mean(), good[v < 0].mean()])
        np.testing.assert_allclose(
            got[i], np.mean(scores, 0) if scores else np.zeros(4)
        )


def test_adam_replay_and_tamper(tmp_path):
    x = torch.randn(80, 32)
    y = torch.randn(80, 50, dtype=torch.double)
    y -= y.mean(0)
    run = fit(tmp_path, "k", x, y, 873, "trained", True)
    layer, opt, z, t, _, _ = initial(x, y, 873, "trained")
    h = restart(tmp_path, run["identity"], layer, opt)
    v = wr.train_step(layer, opt, z, t, len(h) + 1, "trained")
    assert run["next"] == dict(
        loss_before=v["loss_before"],
        weights=fingerprint(layer),
        adam=fingerprint(opt.state_dict()),
    )
    with pytest.raises(AssertionError):
        restart(tmp_path, "wrong", layer, opt)
    (tmp_path / "step-2.pt").write_bytes(b"bad")
    with pytest.raises(ValueError):
        exported(tmp_path, "cpu")


def test_synthetic_matrix_and_curves(tmp_path, monkeypatch):
    import src.evaluate as ev

    # Scaled-down writer and deterministic fake price bank only.
    for k, v in dict(epochs=4, every=2, curve=[0, 2, 4], bootstrap=30).items():
        monkeypatch.setitem(CFG, k, v)
    x = torch.randn(72, 32)
    y = wr.targets(quotes(synthetic(72))[0], [16, 32])
    runs = {
        arm: fit(
            tmp_path / arm, "ab", x if arm != "raw_trained" else x * 2, y, 873, arm
        )
        for arm in CFG["write"]
    }
    fair(runs)
    arms = {arm: exported(tmp_path / arm, "cpu")[1] for arm in CFG["write"]}
    for arm in arms:
        step = runs[arm]["adam_steps"]
        m = params(load(tmp_path / arm / f"axis-{step}.pt"), arms[arm][:2], "cpu")
        assert fingerprint(m) == fingerprint(arms[arm])

    def bank(q):
        c = q[:, -8:].reshape(len(q), -1)
        return np.column_stack([np.ones((len(c), 3)), c]).astype(np.float32)

    def fake(net, q):
        return bank(q)

    monkeypatch.setattr(ev, "encode", fake)
    original = ev.representations

    def scaled(records, raw, arms, dev):
        yield from original(records, raw[:, -32:], arms, dev)

    monkeypatch.setattr(ev, "representations", scaled)
    f = synthetic(120, 3)
    w = synthetic(100, 5)
    g = synthetic(40, 1)
    net = torch.nn.Linear(2, 2)
    args = (f, bank(f.price), w, bank(w.price))
    result = all_scores(net, tmp_path, *args, g, bank(g.price), arms)
    assert set(result["verdict"]) == {"seen", "held"}
    assert all(
        v["raw_all_correct_impossible_by_design"]
        for v in result["trained"]["retrieval"].values()
    )
