import io
import tarfile
import numpy as np
import pytest
import torch
from src import cli, decision, rank, trials, preflight
from src.identity import CFG, read, save
from src.questions import choose, variant, facts
from src.tape import fit_indices
from src.price import turns, turn_summary, Replay
from src.readout import LEARNED

torch.set_num_threads(2)


def scene(n):
    q = np.full((n, 512, 4), 100.0, dtype=np.float64)
    for t in (0, 504):
        q[:, t + 1, 1] = 106
        q[:, t + 4, 2] = 94
    # Ordered extrema with both references and one exceptional crossing.
    q[:, 122, 1] = 101
    q[:, 390, 1] = 102
    q[:, 506, 1] = 108
    # The late block must still permit a high exchange.
    rng = np.random.default_rng(2026)
    q[:, 128:384, 1] += rng.integers(0, 6, (n, 256))
    q[:, 128:384, 2] -= rng.integers(0, 6, (n, 256))
    return q


class Artificial:
    def __init__(self):
        self.q = scene(19)
        self.rows = {
            s: [("A", "A001", i, i) for i in range(19)]
            for s in ("train", "calibration", "development")
        }
        self.fit_rows = self.rows["calibration"][:5]
        self.ids = {}
        self.addr = {}
        for k in ("calibration", "development"):
            self.ids[k], self.addr[k] = choose(self.q)
        self.design = {
            "fit_count": 5,
            "panels": {"development": dict(n=19, mothers=len(self.ids["development"]))},
        }

    def arrays(self, rows):
        return self.q[[r[2] for r in rows]], np.ones(len(rows))


def test_quartet_only_label_changes():
    a = Artificial()
    q = a.q
    addr = a.addr["calibration"]
    assert np.array_equal(a.ids["calibration"], np.arange(len(q)))
    truth = []
    for i in range(4):
        other = variant(q, addr, i)
        np.testing.assert_array_equal(other[..., [0, 3]], q[..., [0, 3]])
        assert ((other != q).sum((1, 2)) == 2 * i.bit_count()).all()
        truth.append(facts(other, addr))
    truth = np.stack(truth, 1)
    assert not truth.sum(1).any()
    result = trials.count4(truth, -truth)
    assert result["strict"] == 0 and result["all_four"] == 19
    assert trials.count4(truth, truth)["strict"] == 19
    assert not trials.locate(np.ones((19, 512, 2)), addr).any()


def test_fit_sees_only_adjacent_calibration():
    q = scene(5)
    label = rank.labels(q, "cpu")
    q[:, :128] *= 4
    q[:, 384:] *= 8
    torch.testing.assert_close(label, rank.labels(q, "cpu"))
    assert label.shape == (5 * 255, 2)
    x = rank.vectors(rank.raw_x(q, "cpu"))
    with pytest.raises(ValueError):
        rank.fit(x.clone().requires_grad_(), label)
    with pytest.raises(ValueError):
        rank.fit(x, torch.zeros_like(label))
    rows = [("p", "c", i * 512, i // 100) for i in range(1724)]
    fit = fit_indices(rows)
    assert len(fit) == len(set(fit)) == 1373
    np.testing.assert_array_equal(fit, fit_indices(rows))
    with pytest.raises(ValueError):
        fit_indices(rows[:-1] + [rows[0]])


def test_adversarial_controls():
    q = scene(3)
    score = trials.control(q, torch.eye(4, dtype=torch.float64)[:, 1:3])
    g = trials.crosses(score["oracle"])
    assert g.shape == (3, 3, 2, 2, 2)
    assert g[0, 0, :, :, 0].tolist() == [[-1, 1], [1, 1]]
    assert not trials.crosses(score["body"]).any()
    assert not trials.crosses(score["close"]).any()
    np.testing.assert_array_equal(g, trials.crosses(score["raw"]))


def test_joint_rule():
    hits = {name: np.ones(300, dtype=bool) for name in trials.ALL}
    for name in ("wrong", "initial", "close", "body"):
        hits[name][:] = False
    r = decision.compare(hits, np.arange(300) % 25)
    assert r["effective"] == 25
    assert decision.local_judgment({"strict": r}, True) == "accessible"
    assert decision.context_judgment(dict(grid=r, hard={"n": 50}), True) == "supported"
    assert (
        decision.context_judgment(dict(grid=r, hard={"n": 49}), True) == "unqualified"
    )
    assert decision.local_judgment({"strict": r}, False) == "unqualified"
    hits["unpack"][:] = False
    t = decision.compare(hits, np.arange(300) % 25)
    assert decision.local_judgment({"strict": t}, True) == "after_write_limited"
    a = dict(
        status="accessible", background={"8_high": "supported", "8_low": "supported"}
    )
    b = dict(
        status="uncertain",
        background={"8_high": "not_established", "8_low": "supported"},
    )
    z = {"873-A": a, "874-A": a, "873-B": b}
    assert decision.decide(z)["both_supported"]
    z["874-A"] = b
    assert not decision.decide(z)["both_supported"]
    assert decision.decide(z)["local"] == "inconclusive"
    with pytest.raises(ValueError):
        decision.decide({"873-A": a})
    z = decision.compare(hits, np.zeros(300))
    assert decision.local_judgment({"strict": z}, True) == "unqualified"


def prior(n, stride=1):
    f = io.BytesIO()
    np.savez(
        f,
        ids=np.arange(n) * stride,
        blocks=np.arange(n),
        per=np.ones((n, 2)),
        mae=np.zeros((n, 3)),
        ticks=np.ones(n),
    )
    return f.getvalue()


def test_price_replay_and_time_blocks(tmp_path):
    panel = Artificial()
    n = len(panel.q)
    t = turn_summary(turns(np.ones((1, 3)), np.array([[1.0, 2.0, 1.0]])))
    assert t["false"] == t["flat_false"] == 1 and t["recall"] is None
    r = Replay(panel.rows["development"], prior(n))
    r.add(slice(0, n), panel.q, panel.q * 1.2, np.ones(n))
    with pytest.raises(ValueError):
        r.finish(tmp_path)
    hits = {k: np.ones(100, dtype=bool) for k in trials.ALL}
    hits["unpack"][:10] = False
    blocks = np.repeat(np.arange(10), 10)
    result = decision.compare(hits, blocks)
    assert np.isclose(result["difference"]["unpack"]["decoded"]["delta"], -0.1)
    assert result["difference"]["unpack"]["decoded"]["ci"][1] == 0


def test_formal_and_resume(tmp_path, monkeypatch):
    # Mock only CUDA, expensive model actions and data. Include actual fit, score,
    # 54 receipts, independent calibration gate, replay, hash-bound resume and export.
    panel = Artificial()
    from src import standalone, heldout

    # Use multiple products, disjoint address spaces and nontrivial direction/order cells.
    q = scene(19)
    for i in range(len(q)):
        q[i, 40 if i % 2 else 290, 1] = 130
        q[i, 290 if i % 2 else 40, 2] = 70
        q[i, -1, 3] = 100 + (1 if i % 4 < 2 else -1)
        q[i, -1, 1] = max(q[i, -1, 1], q[i, -1, 3])
        q[i, -1, 2] = min(q[i, -1, 2], q[i, -1, 3])
    panel.q = np.concatenate((q, q[:12] * 1.1))
    from src import horizon
    from src.tape import BLOCK
    from src.identity import digest

    panel.rows["development"] = [("A", "A001", i * 528, i) for i in range(19)]
    panel.fit_rows = [("B", "B001", (i + 19) * 528, i // 4) for i in range(12)]
    panel.arrays = lambda rows: (
        panel.q[[r[2] // 528 for r in rows]],
        np.ones(len(rows)),
    )
    panel.design["fit_count"] = len(panel.fit_rows)
    panel.tape = np.zeros((31 * 528, 5), dtype=np.int64)
    panel.ticks = {"A001": 1.0, "B001": 0.1}
    ends = {}
    for i in range(31):
        j = i * 528
        t = (
            BLOCK * (i + 10)
            if i < 19
            else BLOCK * ((i - 19) // 4 + 1) + ((i - 19) % 4) * 600
        )
        panel.tape[j : j + 528, 0] = t + np.arange(528)
        panel.tape[j : j + 512, 1:] = np.rint(panel.q[i] * 1e4).astype(int)
        panel.tape[j + 512 : j + 528, 1:] = panel.tape[j + 511, 4] + (i % 3 - 1) * 10000
        ends[j] = j + 528
    panel.future = {}
    expected = {}
    for split, rows in (
        ("fit", panel.fit_rows),
        ("development", panel.rows["development"]),
    ):
        panel.future[split] = horizon.address_clock(panel.tape, rows, ends)
        for h in horizon.H:
            expected[f"{split}_{h}"] = [len(rows), digest([r[2] for r in rows])]
    panel.fit_clock = np.column_stack((panel.future["fit"][:, :2], np.arange(12) // 4))
    monkeypatch.setitem(horizon.SPEC, "neighbors", 4)
    monkeypatch.setitem(horizon.SPEC, "expected", expected)
    monkeypatch.setitem(horizon.SPEC, "draws", 100)
    monkeypatch.setattr(standalone, "K", 4)
    monkeypatch.setattr(heldout, "K", 4)
    monkeypatch.setitem(CFG, "fit_windows", len(panel.fit_rows))
    from src import bank, ladder, cost

    panel.train_runs = []
    panel.rows["train"] = []
    from src.tape import BLOCK

    hist = scene(24)
    panel.q = np.concatenate((panel.q, hist))
    tape = []
    for i in range(12):
        a = 528 * (31 + 2 * i)
        mat = np.zeros((1056, 5), dtype=np.int64)
        mat[:, 0] = -99000 + i * 1100 + np.arange(len(mat))
        mat[:, 1:] = 1000000
        for j in (0, 512):
            mat[j : j + 512, 1:] = np.rint(hist[2 * i + j // 512] * 1e4)
            mat[j, 4] += i * 20000
            panel.rows["train"].append(("x", "c", a + j, int(mat[j + 511, 0]) // BLOCK))
        panel.train_runs.append(("x", "c", a, a + len(mat)))
        tape.append(mat)
    panel.tape = np.concatenate([panel.tape, *tape])
    panel.arrays = lambda rows: (
        np.stack(
            [
                panel.q[r[2] // 528]
                if r[2] < 31 * 528
                else panel.tape[r[2] : r[2] + 512, 1:] / 1e4
                for r in rows
            ]
        ),
        np.ones(len(rows)),
    )
    monkeypatch.setitem(ladder.DESIGN, "small", 8)
    monkeypatch.setitem(ladder.DESIGN, "marks", [1, 2, 3])
    from src import budget, contrast

    monkeypatch.setitem(ladder.DESIGN, "batch", 8)
    monkeypatch.setitem(ladder.DESIGN, "stride", 256)
    monkeypatch.setitem(budget.SPEC, "early", 1)
    monkeypatch.setitem(budget.SPEC, "epochs", [1, 2, 3])
    monkeypatch.setitem(budget.SPEC, "expected", budget.support(ladder.build(panel)))
    monkeypatch.setitem(ladder.DESIGN, "shard", 47)
    monkeypatch.setitem(ladder.DESIGN, "width", 4)
    monkeypatch.setitem(ladder.DESIGN, "expected", ladder.build(panel).spec)
    monkeypatch.setattr(cost, "synthetic", lambda *a: dict(projected_minutes=1, peak=2))
    monkeypatch.setattr(cost, "encoding", lambda *a: 0.005)
    root = tmp_path / "code"
    for k in ("delivery-ticks.json", "publication.json", "release.json"):
        save(root / k, {"files": {}})
    dev = torch.device("cpu")
    monkeypatch.setattr(cli, "ROOT", root)
    monkeypatch.setattr(cli, "setup", lambda: (dev, {"unit": True}))
    monkeypatch.setattr(cli, "inputs", lambda: None)
    monkeypatch.setattr(cli, "offline_ticks", lambda: None)
    monkeypatch.setattr(cli, "Panel", lambda *a: panel)

    def packages(*args):
        return {
            "public.pt": b"",
            "proof.pt": b"",
            "start.pt": b"",
            "scores/native-1.npz": prior(19, 528),
        }

    monkeypatch.setattr(cli, "contents", packages)
    mock = torch.nn.Linear(1, 1).requires_grad_(False).eval()
    monkeypatch.setattr(
        cli, "restore", lambda *a: (mock, mock, dict(trained="a", initial="b"))
    )
    monkeypatch.setattr(cli, "unchanged", lambda *a: None)
    monkeypatch.setattr(cli, "pilot", lambda *a: dict(seconds_per_window=1, peak=3))
    monkeypatch.setattr(
        cli, "capacity", lambda *a: dict(fit_seconds=1, fit_iterations=1, peak=1)
    )
    monkeypatch.setattr(rank, "audit", lambda *a: {})
    monkeypatch.setattr(rank, "matrices", lambda *a: None)

    def views(net, zero, q):
        x = torch.nn.functional.pad(rank.raw_x(q, dev), (0, 508))
        z = np.zeros((len(q), 4096), dtype="f4")
        z[:, 3:2051] = x[:, :, :4].numpy().reshape(len(q), -1)
        return {k: x for k in LEARNED}, q, z, z.copy()

    for m in (rank, trials):
        monkeypatch.setattr(m, "features", views)
    monkeypatch.setattr(bank, "encode_batch", lambda m, q: views(m, m, q)[2])
    work = tmp_path / "out"
    work.mkdir()
    with pytest.raises(ValueError):
        cli.execute(work, "run")
    from src import skill

    original = skill.targets

    def after_seal(obj, split):
        assert split == "development"
        assert all(
            (work / arm / "predict/receipt.json").is_file() for arm in CFG["arms"]
        )
        for arm in CFG["arms"]:
            for size in ladder.SIZES:
                assert (work / arm / ("predict_" + size) / "receipt.json").is_file()
            for pool in budget.POOLS:
                for h in horizon.H:
                    assert (
                        work / arm / contrast.part(pool) / f"fixed-{h}.npz"
                    ).is_file()
        return original(obj, split)

    monkeypatch.setattr(skill, "targets", after_seal)
    cli.execute(work, "preflight")
    assert not (work / "references").exists()
    cli.execute(work, "run")
    assert read(work / "summary.json")["decision"]["local"] != "accessible"
    done = read(work / "complete.json")
    assert done["packages"]["review"]["members"] == 116
    assert read(work / "summary.json")["decision"]["external"] == dict(
        independent="unqualified", geometry="unqualified"
    )
    scores = read(work / "summary.json")["decision"]["predictive"]
    assert set(scores) == set(horizon.SPEC["primary"])
    assert all(x != "incremental" for x in scores["close_1"].values())
    assert (
        read(work / "873-A/future_scores/result.json")["questions"]["close_1"]["n"]
        == 19
    )
    assert read(work / "873-A/predict/result.json")["all_queries"] == 19
    with np.load(work / "873-A/predict/predictions-1.npz") as data:
        assert data["cosine_content"].shape == (19, 6)
        np.testing.assert_allclose(data["naive"][:, 5], q[:, -1, 3])
    ext = read(work / "873-A/scores/result.json")["external"]
    assert ext["robust"]["full"]["status"] == "unqualified"
    assert ext["robust"]["bounded"]["status"] == "unqualified"
    with np.load(work / "873-A/native/external.npz") as z:
        for key in heldout.blind.ALL:
            assert z["full_" + key].shape == z["cross_" + key].shape == (19,)
            assert z["bounded_" + key].shape == (19, 19)
    assert sum(ext["independent"]["n"]) > 0
    assert ext["independent"]["n"] == ext["geometry"]["n"]
    # A staged restart after losing only the final aggregation, not the scores.
    (work / "complete.json").unlink()
    (work / "874-A/scores/receipt.json").unlink()
    cli.execute(work, "run")
    done = read(work / "complete.json")
    with tarfile.open(work / "download/seven-layer-v3-review.tar.gz") as f:
        assert {"curves/curves.csv", "curves/curves.html"}.issubset(f.getnames())
        assert len(f.getnames()) == 116
        assert len(f.extractfile("matched/fixed.csv").read().splitlines()) == 8737
        assert len(f.extractfile("matched/effects.csv").read().splitlines()) == 25705
        report = f.extractfile("matched/fixed.html").read()
        assert b"__TABLE__" not in report and b"873-A" in report
        assert f.extractfile("curves/curves.html").read().count(b"<svg") == 18
        assert len(f.extractfile("curves/curves.csv").read().splitlines()) == 1054
    assert read(work / "873-A/native/result.json")["price"]["drift_bp"] == 0
    cli.execute(work, "run")
    assert done == read(work / "complete.json")
    sealed = work / "873-B/predict/predictions-5.npz"
    original_bytes = sealed.read_bytes()
    sealed.write_bytes(original_bytes + b"x")
    with pytest.raises(ValueError, match="uncommitted"):
        skill.submissions(work, read(work / "complete.json")["plan"])
    sealed.write_bytes(original_bytes)
    path = work / "873-A/matched_medium/fixed-1.npz"
    data = path.read_bytes()
    path.write_bytes(data + b"!")
    plan = read(work / "plan.json")
    with pytest.raises(ValueError, match="Invalid file"):
        contrast.submissions(work, done["plan"], plan["binding"]["design"]["matched"])
    path.write_bytes(data)
    p = work / "plan.json"
    p.write_text("{}")
    with pytest.raises(ValueError):
        cli.execute(work, "run")


def test_estimate():
    design = {"fit_count": 1373, "panels": {"development": dict(n=14110, mothers=6005)}}
    s = preflight.estimate(
        design,
        {k: dict(seconds_per_window=1, peak=1) for k in CFG["arms"]},
        dict(fit_iterations=20, peak=8, fit_seconds=1),
    )
    assert s["windows_per_arm"] == 33498 and s["measured_peak_gib"] == 8
