"""Artificial only. No weight evaluation on market data."""

import numpy as np
import pytest
import torch
from src.identity import CFG, read
from src.data import Panel, prices, pack_grid, clear, gather, batch, plan, drop
from src.matrix import Matrix
from src.train import loss
from src.attention import Memory
from src.inference import record, recover, check
from src.transport import encode, decode
from src.size import bounds
from src.delivery import checkpoint, restore
from src.measure import decision, blocks, distributions
from src.questions import Questions, role, find_wicks, WICK_GROUPS
from src.evaluate import project, windows, read_scores, cross, baselines, monitor
from src.wick import twins, trace
from src.address import parents
from src.panel import accuracy


def panel(n=24, seed=222):
    gen = np.random.default_rng(seed)
    close = gen.integers(-80, 81, (n, 2, 735)).cumsum(-1) + 1000000
    op = close + gen.integers(-46, 47, close.shape)
    high = np.maximum(op, close) + gen.integers(0, 100, close.shape)
    low = np.minimum(op, close) - gen.integers(0, 100, close.shape)
    raw = np.stack([op, high, low, close], -1) / 100
    return Panel(
        [("X", "X1", j // 2, 1470 * j, 1470 * j + 735, 1) for j in range(n)], raw
    )


def inputs():
    p = panel(16)
    v = plan(103, 5726)[:5].copy()
    v[:, :, 0] = np.arange(16)
    return torch.tensor(p.q), torch.tensor(v)


def test_addresses():
    t = 30 * 40320 + 1400 + np.arange(735)
    a = {"m": np.r_[t, t + 10080]}
    r = [["X", "X1", 1, "train", 0, 1470]]
    assert len(parents(a, r, "train")) == 1
    assert not parents(a, r, "development")
    a["m"][-1] += 1
    assert not parents(a, r, "train")
    with pytest.raises(ValueError):
        parents(a, r, "final")
    for seed in (103, 104):
        m = plan(seed, 5726)
        assert m.shape == (4096, 16, 5)
        assert len(np.unique(m[:, :, :2].reshape(-1, 2), axis=0)) == 65536
        assert np.all(np.diff(np.sort(m[:, :, 0], axis=1), axis=1) > 0)
        assert set(np.bincount(m[:, :, 0].ravel())) == {11, 12}


def test_slide_mask_and_price():
    a, s = inputs()
    x, pref, valid, seen = batch(a, s[0])
    assert torch.equal(x[::2, -1], a[torch.arange(16), 0, s[0, :, 1] + 511])
    assert torch.equal(x[1::2, -1], a[torch.arange(16), 1, s[0, :, 1] + 511])
    assert torch.equal(pref, clear(x, valid))
    assert not (pref[~valid] != 0).any()
    y = x.clone()
    y[~seen] += 300
    after = seen[:, 1:] & ~seen[:, :-1]
    y[:, 1:, :2][after] -= 156
    assert torch.equal(clear(x, seen), clear(y, seen))
    raw = panel(16).grid
    for j in [0, 9, 223]:
        g = raw[:, :, j : j + 512].reshape(-1, 512, 4)
        q = gather(a, torch.arange(16), torch.full((16,), j))
        assert np.array_equal(q.numpy(), pack_grid(g))
        assert np.array_equal(prices(q.numpy(), g[:, 0, 0]), g)
    torch.manual_seed(13)
    net = Memory()
    v = check(net, x[:6])
    for j, row in enumerate(v):
        assert len(encode(row)) <= bounds(a.numpy()[j // 2, j % 2])[s[0, j // 2, 1]]
        assert np.array_equal(decode(encode(row)), row)
    code, anchor = record(net, np.exp(raw[0, 0, :512] / 1.0e6))
    back, _ = recover(net, code, anchor)
    assert np.array_equal(np.rint(np.log(back) * 1.0e6), raw[0, 0, :512])
    left = net(windows(a, 0, 1)[0::2], True)
    right = net.recover(left, True)
    neutral = right[1:].clone()
    neutral[:, -1] = 0
    assert torch.equal(drop(right[:-1]), neutral)
    assert torch.equal((left[1:] - net(neutral, True))[:, -1], right[1:, -1])
    assert torch.equal(neutral[:, :-1, 1], right[1:, :-1, 1])


def test_factorial_identity():
    torch.manual_seed(103)
    net = Memory()
    q, s = inputs()
    b = batch(q, s[0])
    grad = {}
    first = None
    assert CFG["arms"] == dict(
        A=[False, False], B=[True, False], C=[False, True], D=[True, True]
    )
    for arm, flags in CFG["arms"].items():
        v = loss(net, b, flags)
        if first is None:
            first = v.detach()
        assert torch.equal(first, v)
        g = torch.autograd.grad(v @ v.new_tensor(CFG["weights"]), net.parts()[0])
        grad[arm] = torch.cat([w.flatten() for w in g])
    torch.testing.assert_close(
        grad["D"] - grad["C"], grad["B"] - grad["A"], rtol=1.0e-5, atol=1.0e-7
    )
    assert torch.linalg.vector_norm(grad["D"] - grad["B"]) > 0
    assert torch.linalg.vector_norm(grad["D"] - grad["C"]) > 0


def test_matrix_resume(tmp_path):
    torch.set_num_threads(1)
    x, t = inputs()
    trial = Matrix(104, torch.device("cpu"))
    assert trial.initial != Matrix(103, torch.device("cpu")).initial
    trial.advance(x, t, True)
    assert len(set(trial.hashes().values())) == 4
    checkpoint(tmp_path, trial, "plan", {})
    trial2, _ = restore(tmp_path, 104, torch.device("cpu"), "plan")
    assert trial.advance(x, t) == trial2.advance(x, t)
    assert trial.hashes() == trial2.hashes()
    with pytest.raises(ValueError):
        restore(tmp_path, 104, torch.device("cpu"), "wrong")
    f = tmp_path / read(tmp_path / "latest.json")["file"]
    f.write_bytes(f.read_bytes()[:-5])
    with pytest.raises(ValueError):
        restore(tmp_path, 104, torch.device("cpu"), "plan")


def test_wick_and_label_boundaries():
    p = panel(24)
    q = torch.tensor(p.q)
    x = Questions(p)
    for i in range(3):
        for j in (0, 17, 223):
            g = p.grid[i, :, j : j + 512]
            for side, sgn in enumerate((1, -1)):
                u = g[:, :, [1, 2][side]] * sgn
                c = g[:, :, 3] * sgn
                y = []
                for a in range(2):
                    y.append([])
                    for b in range(2):
                        ref = max(u[a, -33:-1]) - c[a, -2]
                        y[a].append(
                            0
                            if c[b, -1] - c[b, -2] > ref
                            else (1 if u[b, -1] - c[b, -2] > ref else 2)
                        )
                    assert y[a][a] == x.y[i, j, a, side]
                positive = np.array(y) == 1
                assert x.cross[i, j, side] == int(
                    np.array_equal(positive, np.eye(2))
                ) - int(np.array_equal(positive, 1 - np.eye(2)))
            for k, v in enumerate(g):
                delta = abs(np.diff(v[:, 3]))
                assert x.quiet[i, j, k] == (
                    delta[-33:-1].mean() < delta[-65:-33].mean()
                    and delta[-1] > delta[-33:-1].mean()
                )
                assert x.order[i, j, k] == np.sign(
                    np.argmin(v[:, 2]) - np.argmax(v[:, 1])
                )
    for _, far, lower in WICK_GROUPS:
        a = find_wicks(p, far, 20, lower)
        v, at = twins(q, a, lower)
        assert torch.all((v[::2] != v[1::2]).sum((1, 2)) == 1)
        assert ((511 - at > 32) == far).all()
        g = prices(v.numpy(), np.zeros(len(v), "i8"))
        if lower:
            g = -g[..., [0, 2, 1, 3]]
        high = g[:, 0 if far else 479 : -1, 1].max(-1)
        y = role(high, g[:, -1, 1], g[:, -1, 3])
        assert np.array_equal(y.reshape(-1, 2), a[:, 4:])
        obs = trace(Memory(), v, at)
        assert np.array_equal(obs["source"], obs["inverse"])
        assert (obs["stored_gaps"][:, 0] == obs["stored_gaps"][:, 1]).all(1).sum() == (
            obs["integer_write"][:, 0] == obs["integer_write"][:, 1]
        ).all(1).sum()


def test_scoring():
    p = panel(6)
    q = torch.tensor(p.q)
    a = Questions(p)
    b = Questions(panel(6, 876))
    z = torch.tensor(b.p.q)
    fixed = baselines(a, b, q, z)
    m = Memory()
    coeff, score, info = read_scores(
        a, b, project(m, q, False)[0], project(m, z, True)[0]
    )
    cross(m, b, z, coeff)
    assert info["estimate"][0][0] == pytest.approx(
        np.mean(
            [
                np.nanmean(score[s + str(k)])
                for s in ["upper", "lower"]
                for k in range(3)
            ]
        )
    )
    r = {k: score for k in ["initial", *CFG["arms"]]}
    r.update({k: h[1] for k, h in fixed.items()})
    gate = decision(r, {k: {"ok": True} for k in CFG["arms"]}, b, True)
    assert not gate["role_gate"] and gate["price_protected"]
    assert gate["contrasts"]["D-C"] == np.zeros((4, 3)).tolist()
    assert fixed["time"][2]["estimate"][0][0] == pytest.approx(1 / 3)
    assert accuracy(p)["storage"]["count"] == 6 * 448
    assert len(monitor({"A": m}, q)["A"]) == 4
    assert len(distributions(score, blocks(b))) == 10001


def test_storage_limit():
    # Set all 300 parity positions to one, including the reset row.
    x = np.zeros((735, 4), dtype="i8")
    x[:, 1] = np.arange(735) % 41 - 20
    x[:, 0] = np.arange(735) % 7 - 3
    for j in [0, 1, 73, 223]:
        y = x[j : j + 512].copy()
        y[0, 0] -= y[0, 1]
        y[0, 1] = 0
        y[:300, 1] = 2 * y[:300, 1] + 1
        assert np.array_equal(decode(encode(y)), y)
        assert len(encode(y)) <= bounds(x)[j]


def test_isolated_restore(tmp_path, monkeypatch):
    from src import delivery
    from src.cli import write_plan, verify
    from src.identity import ROOT, sha, save
    import shutil

    root = ROOT
    if not (root / "release.json").exists():
        # Temporary synthetic fixture only. A sealed checkout always uses its real manifest.
        root = tmp_path / "fixture"
        for name in ("src", "configs"):
            shutil.copytree(
                ROOT / name, root / name, ignore=shutil.ignore_patterns("__pycache__")
            )
        files = {
            f.relative_to(root).as_posix(): sha(f)
            for f in root.rglob("*")
            if f.is_file()
        }
        save(
            root / "release.json",
            dict(id=ROOT.name, schema="babel.experiment.release.v1", files=files),
        )
        monkeypatch.setattr(delivery, "ROOT", root)
    ident = dict(release=sha(root / "release.json"))
    p = panel(16)
    data, stream = inputs()
    addr = {"stream": stream.numpy()}
    w = [0.20, 0.30, 0.07, 0.35, 0.08]
    token = write_plan(
        tmp_path,
        ident,
        {},
        addr,
        {},
        synthetic=True,
        calibration={"decision": {"weights": w}},
    )
    with pytest.raises(ValueError):
        verify(tmp_path, ident, {}, addr)
    trial = Matrix(103, torch.device("cpu"), w)
    trial.advance(data, stream, True)
    folder = tmp_path / "state"
    checkpoint(folder, trial, token, {})
    delivery.export(
        tmp_path,
        folder,
        tmp_path / "pilot.tar.gz",
        trial,
        p,
        stream.numpy(),
        pilot=True,
        synthetic=True,
    )
    assert trial.step == 2 and read(folder / "replayed.json")["name"] == "pilot.tar.gz"
    # Formal layout through a second isolated process. Short, synthetic states only.
    from src.charts import publish

    curve = {"0": {k: {"held": {}, "train": {}} for k in CFG["arms"]}}
    checkpoint(folder, trial, token, curve)
    publish(folder, trial, curve, final=True)
    save(folder / "metrics.json", {"monitor": curve})
    delivery.arrays(folder / "evidence.npz", dict(synthetic=np.array([1])))
    delivery.export(
        tmp_path,
        folder,
        tmp_path / "final.tar.gz",
        trial,
        p,
        stream.numpy(),
        synthetic=True,
    )
    assert trial.step == 2 and read(folder / "replayed.json")["name"] == "final.tar.gz"


def test_short_matrix(tmp_path, monkeypatch):
    from src import cli, delivery
    from src.identity import save

    torch.set_num_threads(1)
    cpu = torch.device("cpu")
    p = panel(16)

    def stress(seed):
        p = panel(8, seed)
        raw = p.raw.copy()
        # Two reproducible high-only transitions per range at first endpoint.
        for i, idx in enumerate([505, 300]):
            raw[i, :, :511, :] = 10000
            raw[i, :, idx, 1] = 10002
            raw[i, 0, 511] = [10000, 10002.5, 10000, 10001.5]
            raw[i, 1, 511] = [10000, 10001.5, 10000, 10000.5]
            raw[i + 2] = 20000 - raw[i][..., [0, 2, 1, 3]]
        return Questions(Panel(p.rows, raw))

    ca, de = stress(42), stress(43)
    for t in ca, de:
        t.wicks = {
            label: find_wicks(t.p, far, 16, lower) for label, far, lower in WICK_GROUPS
        }
        for v in t.wicks.values():
            assert set(v[:, 4:].ravel()) == {0, 1, 2}
    q, stream = inputs()
    monkeypatch.setitem(CFG, "steps", 2)
    monkeypatch.setitem(CFG, "checkpoint", 1)
    monkeypatch.setitem(CFG, "monitor_every", 2)
    monkeypatch.setitem(CFG, "train_probe_steps", 1)
    monkeypatch.setitem(CFG, "bootstrap", 25)
    stats = {"pilots": [dict(init=Matrix(103, cpu).initial)]}
    token = cli.write_plan(
        tmp_path,
        {},
        dict(physical=accuracy(p)),
        {"spec": stream.numpy()},
        stats,
        synthetic=True,
    )

    def mock_archive(work, folder, dest, trial, *_):
        assert trial.step == 2 and len(trial.log) == 2
        save(
            folder / "replayed.json",
            delivery.bundle(dest, {"metrics.json": folder / "metrics.json"}),
        )

    monkeypatch.setattr(cli, "export", mock_archive)
    # Simulate a power cut after the first common checkpoint.
    state = Matrix(103, cpu)
    state.advance(q, stream, True)
    folder = tmp_path / "seed-103"
    checkpoint(folder, state, token, {})
    controls = baselines(ca, de, torch.tensor(ca.p.q), torch.tensor(de.p.q))
    args = tmp_path, p, ca, de, stream.numpy(), 103, token, cpu, controls
    result = cli.run_seed(*args)
    assert result == cli.run_seed(*args)
    info = read(folder / "metrics.json")
    assert set(info["monitor"]) == {"0", "2"}
    stats = read(folder / "curves.json")
    assert stats["semantic"] == info["monitor"] and len(stats["gradient"]) == 1
    assert stats["semantic"]["0"]["D"] == stats["semantic"]["0"]["A"]
    assert set(stats["semantic"]["2"]["D"]["held"]) >= {
        "role",
        "order",
        "quiet",
        "direction",
        "context",
        "learned_role",
    }
    assert (folder / "curves.html").is_file()
    assert result["context_gate"] == info["arms"]["D"]["price"]["context_ok"]
    assert "learned" in info["arms"]["D"] and "gap_only" in info["arms"]["D"]
    with np.load(folder / "training.npz", allow_pickle=False) as archive:
        assert archive["data"].shape == (2, 4, 61)
        assert archive["steps"].tolist() == [1, 2]
        assert archive["arms"].tolist() == list(CFG["arms"])
    for k in CFG["arms"]:
        for side, _, _ in WICK_GROUPS:
            r = info["arms"][k][side]
            assert r["inverse"]["equal"] == 0
            assert (
                sum(z["first_equal"] or 0 for z in r.values())
                == r["projection"]["equal"]
            )
    with np.load(folder / "evidence.npz", allow_pickle=False) as ev:
        assert all(k + "_far_projection" in ev for k in CFG["arms"])
