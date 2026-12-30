import io
import tarfile
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from src import search, cli, replay, blind, grade, storage, frozen
from src.identity import CFG, read, save
from src.address import PanelIndex
from src.inference import encode_batch, decode
from src.model import Model


def test_synthetic_real_architecture_independent_readback():
    torch.set_num_threads(2)
    torch.manual_seed(7821)
    model = Model().eval().requires_grad_(False)
    start = frozen.fingerprint(model)
    assert sum(p.numel() for p in model.parameters()) == 43361380
    v = np.tile([1.0, 1.03, 0.991, 1.02], (2, 512, 1))
    v[1, 10:] *= 1.013
    z = encode_batch(model, v)
    u = encode_batch(model, v[:1])
    assert np.linalg.norm(
        search.content(z)[0] - search.content(u)[0]
    ) < 1e-5 * np.linalg.norm(search.content(u)[0])
    y = decode(model, z)
    assert np.isfinite(y).all() and (y > 0).all() and y.shape == v.shape
    assert frozen.fingerprint(model) == start and all(
        p.grad is None for p in model.parameters()
    )


def test_blind_balance_and_exclusions():
    idx = SimpleNamespace(blocks=np.arange(540) % 27, history=np.arange(6))
    t = {k: np.full(540, i) for i, k in enumerate(cli.tags())}
    deck = blind.sample(
        idx, t, np.ones(540, bool), dict(prior_q=list(range(20)), prior_l=[5])
    )
    primary = [r for r in deck if r["repeat"] == -1]
    assert len(deck) == 120 and len(set(a["q"] for a in primary)) == 108
    assert min(d["q"] for d in deck) >= 20
    for v in deck[108:]:
        u = deck[v["repeat"]]
        assert (v["l"], v["r"], v["q"]) == (u["r"], u["l"], u["q"])
    s = blind.count(deck, [["R" if v["swap"] else "L", "N", "neither"] for v in deck])
    assert all(
        v["choice"] == {"X": 27} and v["usable_x"] == 0 and v["repeat_order"] == 3
        for v in s.values()
    )
    assert not blind.sample(
        idx, t, np.ones(540, bool), dict(prior_q=[], prior_l=list(range(6)))
    )


def test_end_to_end_with_synthetic_prices(tmp_path, monkeypatch):
    rng = np.random.default_rng(987)
    n, m = 120, 32
    p = np.array(["a"] * 16 + ["c"] * 16 + ["a", "b", "c"] * (n // 3))
    t = np.arange(n + m) * 512
    idx = PanelIndex(
        t,
        p,
        p,
        np.arange(m),
        np.arange(n),
        np.arange(n) % 20,
        np.stack([np.flatnonzero(p[:m] != prod)[:8] for prod in p[m:]]),
        np.full(n, m),
    )
    x = np.full((m + n, 512, 4), 100000, dtype="<i8")
    x[:, :, 1:3] = [105000, 95000]
    x[:, :, 3] += rng.integers(-1500, 1500, (m + n, 512))
    x[:, -1, 3] = 100001
    tape = np.column_stack(
        [
            np.arange(len(t) * 512)
            + int(np.datetime64("2024-01-01", "m").astype(int))
            - (m + 60) * 512,
            x.reshape(-1, 4),
        ]
    )
    devdata = SimpleNamespace(blocks=idx.blocks, tick=np.ones(n))
    panel = SimpleNamespace(
        tape=tape, rows={"dev": list(zip(p[m:], p[m:], t[m:]))}, get=lambda key: devdata
    )

    def code(model, raw):
        u = raw.reshape(len(raw), -1)
        w = np.tile(u - u.mean(1, keepdims=True), (1, 2))[:, :4093]
        z = np.zeros((len(w), 4096), dtype="f4")
        z[:, :3] = [512, 10, 1]
        z[:, 3:] = np.roll(w, model, axis=1)
        if model % 2:
            z[:, 3::2] *= 0.2
        return z

    monkeypatch.setattr(search, "encode_batch", code)
    monkeypatch.setattr(
        search, "decode", lambda net, z: np.full((len(z), 512, 4), 10.0)
    )
    files = {}
    plan = "synthetic"
    loc = tmp_path / "work"
    for i, k in enumerate(cli.tags()):
        files[k] = search.compute(
            loc / k,
            plan,
            None if k == "price" else i,
            tape,
            idx,
            k in CFG["arms"],
            "cpu",
        )
    ranks = cli.seal(loc, plan, files)
    assert not (loc / "checks.npz").exists()
    assert files["price"] == search.compute(
        loc / "price", plan, None, tape, idx, False, "cpu"
    )
    anchor = dict(ids=idx.eight, **{k: d["eight"] for k, d in ranks.items()})
    native = {}
    for arm in CFG["arms"]:
        f = io.BytesIO()
        ma = ranks[arm]["price"]
        np.savez(
            f,
            ids=t[m:],
            blocks=idx.blocks,
            ticks=devdata.tick,
            mae=ma[:, :3],
            per=np.column_stack([np.zeros(n), ma[:, 3:]]),
        )
        native[arm] = f.getvalue()
    data = tmp_path / "mock"
    data.mkdir()
    save(data / "release.json", dict(files={}))
    save(data / "delivery-ticks.json", {})
    np.savez(data / "replay8.npz", **anchor)
    monkeypatch.setattr(cli, "ROOT", data)
    monkeypatch.setattr(replay, "old8", lambda z, i: replay.aligned(z, i, anchor))
    monkeypatch.setattr(blind, "verify", lambda: "test")
    monkeypatch.setattr(cli, "SCOPE", dict(prior_q=[], prior_l=[]))
    monkeypatch.setattr(grade, "reproduce", lambda report: None)
    save(loc / "plan.json", {})
    save(loc / "plan-receipt.json", {})
    panels, _ = cli.universe.split(idx, tape)
    monkeypatch.setattr(cli.diagnostics, "check_arithmetic", lambda result: {})
    cli.finish(
        loc,
        plan,
        dict(commit="mock", release="test"),
        files,
        idx,
        panel,
        native,
        {},
        panels,
        "cpu",
    )
    assert cli.completed(loc, plan)
    with tarfile.open(loc / "download/gallery-v2-full.tar.gz") as arc:
        assert len([n for n in arc.getnames() if n.startswith("cache/")]) == 20
    assert read(loc / "supplement.json")["affects_primary"] is False
    with np.load(loc / "supplement.npz", allow_pickle=False) as extra:
        assert extra["main_by_query"].shape == (n, 13, 3, 8)
        assert extra["unseen_by_query"].shape == (60, 13, 3, 8)
        assert np.all(extra["unseen_selected"] >= m)
        assert np.all(extra["matched_seen_selected"] < m)
    detail = storage.arrays(loc / "checks.npz")
    assert detail["873-A_order"].shape == (n, 5, 3)
    assert not read(loc / "result.json")["semantic_claim"]
    assert not read(loc / "result.json")["both"]
    with tarfile.open(loc / "download/gallery-v2-review.tar.gz") as r:
        assert "key.json" in r.getnames() and "blind.html" in r.getnames()
    a = read(loc / "key.json")
    assert a["deck"]
    assert "873-A" not in (loc / "blind.html").read_text()
    values = [["L", "N", "neither"] for _ in a["deck"]]
    save(loc / "answers.json", values)
    blind.seal(loc, loc / "answers.json")
    blind.join(loc, loc / "answers.json")
    save(loc / "answers.json", values[:-1])
    with pytest.raises(ValueError):
        blind.join(loc, loc / "answers.json")
    (loc / "download/gallery-v2-full.tar.gz").write_bytes(b"bad")
    with pytest.raises(ValueError):
        cli.completed(loc, plan)


def test_demands_all_sealed(tmp_path):
    with pytest.raises(AssertionError):
        cli.seal(tmp_path, "x", {})
    assert not (tmp_path / "ranks.json").exists()


def test_missing_receipt_no_fallback(tmp_path):
    idx = SimpleNamespace(m=1, offsets=np.arange(2))
    with pytest.raises(ValueError):
        search.embeddings(tmp_path, "old", None, None, idx, False, replay_only=True)


def test_preflight_no_dev_forward(monkeypatch, tmp_path):
    # No real data, GPU, or weights. Use the complete pilot logic and timing calls.
    from src.runtime import GIB

    rng = np.random.default_rng(11)
    tape = np.zeros((512 * 200, 5), dtype="<i8")
    tape[:, 1:] = rng.integers(100000, 101000, size=(len(tape), 4))
    idx = PanelIndex(
        np.arange(350) * 512,
        np.zeros(350),
        np.zeros(350),
        np.arange(200),
        np.arange(150),
        np.arange(150),
        np.ones((150, 8)),
        np.full(150, 200),
    )

    def get(key):
        assert key == "witness"
        return SimpleNamespace(price=tape[:2048, 1:].reshape(4, 512, 4) / 1e4)

    panel = SimpleNamespace(
        get=get, rows=dict(write=[("p", "a", 512 * i) for i in range(200)]), tape=tape
    )

    def encode(net, x):
        assert (x > 0).all()
        z = np.ones((len(x), 4096), dtype="f4")
        z[:, 0] = 512
        z[:, 3:2051] = x.reshape(len(x), -1)
        return z

    monkeypatch.setattr(cli, "encode_batch", encode)
    monkeypatch.setattr(cli, "price_checks", lambda *a: np.ones(5))
    monkeypatch.setattr(cli.torch.cuda, "reset_peak_memory_stats", lambda dev: None)
    monkeypatch.setattr(cli.torch.cuda, "max_memory_reserved", lambda dev: 2 * GIB)
    dev = torch.device("cpu")
    pilot = cli.pilot("a", "b", panel, dev, idx)
    assert pilot["peak_gib"] == 2 and pilot["seconds"] > 0
    assert pilot["timing"]["trained"]["decoder_p90"] > 0
    assert pilot["timing"]["initial"]["decoder_p90"] == 0


def test_breaks_if_other_weight_or_plan(tmp_path):
    from src.identity import stamp

    save(tmp_path / "plan.json", dict(contract={"arm": "a"}))
    save(tmp_path / "plan-receipt.json", stamp(tmp_path / "plan.json"))
    assert storage.locked(tmp_path, {"arm": "a"})[0]["contract"] == {"arm": "a"}
    with pytest.raises(ValueError):
        storage.locked(tmp_path, {"arm": "b"})


def test_reject_wrong_mode(tmp_path):
    idx = SimpleNamespace(m=1, offsets=np.arange(2))
    with pytest.raises(ValueError):
        search.embeddings(tmp_path / "873-A", "a", None, None, idx, True)


def test_veto_close_tie_and_switch():
    n = 4
    idx = SimpleNamespace(
        eight=np.tile(np.arange(8), (n, 1)), queries=np.arange(n), history=np.arange(8)
    )
    a = np.zeros((n, 8))
    a[0, 2] = 0.0000005
    b = a.copy()
    b[0, 1] = 1e-6
    out = replay.aligned({"net": dict(eight=b)}, idx, {"net": a, "ids": idx.eight})
    assert out["net"]["switched"] == 1
    b[0, 1] = 0.01
    with pytest.raises(ValueError):
        replay.aligned({"net": dict(eight=b)}, idx, {"net": a, "ids": idx.eight})
