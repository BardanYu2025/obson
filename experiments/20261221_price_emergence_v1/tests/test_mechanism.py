from pathlib import Path
import json
import hashlib
import torch
import numpy as np
from src.artificial import tape, clean, select
from src.codec import Model, flanks
from src.objective import losses, profile, displacement, groups
from src.data import CFG, code, batches
from src.evaluation import draw, linear, triples, pricescore
from src.market import as_scores, reference, exam
from src.screen import train_one
from src.check import apply
from src.compare import boot


def small(w):
    t = tape(4, 212)
    x, old = clean(t[:, 1:513]), clean(t[:, :512])
    m = select(4, 134, w)
    q = code(torch.cat([x, old, x, x]), torch.cat([torch.ones_like(m)] * 2 + [m, ~m]))
    return q, x, old, m, w


def test_links():
    p = Path(__file__).resolve().parents[1]
    seal = (
        json.loads((p / "release.json").read_text())
        if (p / "release.json").exists()
        else None
    )
    if seal:
        for f, s in seal["files"].items():
            assert hashlib.sha256((p / f).read_bytes()).hexdigest() == s


def test_past_future_are_distinct():
    x = torch.zeros(1, 512, 1)
    x[:, 255] = 2
    for k, v in enumerate(flanks(x)):
        w = (8, 32, 128)[k // 2]
        truth = torch.zeros_like(x)
        if k % 2:
            truth[:, 255 - w : 255] = 2 / w
        else:
            truth[:, 256 : 256 + w] = 2 / w
        assert torch.equal(v, truth)


def test_gates_and_common_forward():
    torch.manual_seed(134)
    net = Model()
    b = small(8)
    w = torch.tensor(CFG["weights"])
    ref = losses(net, b, 3)
    for i in range(4):
        assert torch.equal(ref, losses(net, b, i))
        v = profile(net, b, i, w)
        assert min(v["norm"][: i + 1]) > 0 and not any(v["norm"][i + 1 :])
    assert sum(map(len, groups(net))) == len(list(net.parameters()))


def test_widths_and_restore():
    torch.manual_seed(29)
    model = Model()
    optim = torch.optim.AdamW(model.parameters(), lr=0.003)
    for w in CFG["widths"]:
        b = small(w)
        q, x, prev, m, _ = b
        assert torch.all(m == m[0]) and torch.all(m.sum(1) == 256)
        assert not q.chunk(4)[2][~m].any() and not q.chunk(4)[3][m].any()
        assert torch.equal(m, m[:, ::w].repeat_interleave(w, 1))
        assert torch.allclose(
            displacement(x, w) * w**0.5,
            x[:, :, 0].reshape(4, -1, w).sum(2) - x[:, ::w, 0] - x[:, ::w, 1],
            atol=1e-5,
        )
        for arm in range(4):
            row = train_one(model, optim, arm, b, torch.tensor(CFG["weights"]))
            assert np.isfinite(row).all()
            a = model.distribution(model(q), w)
            assert (a.diff(dim=2) >= 0).all()
        apply(model, q.numpy(), True)


def test_common_stream_and_anchors():
    u = next(batches(103))
    v = next(batches(103))
    assert all(torch.equal(a, b) for a, b in zip(u[:-1], v[:-1]))
    q, x, old, m, w = u
    assert torch.equal(x[:, :-1, 1:], old[:, 1:, 1:])
    assert torch.equal(q.chunk(4)[2], code(x, m))
    assert torch.equal(q.chunk(4)[3], code(x, ~m))


def test_probe_and_no_extra_state():
    x, y = draw(24, 22, False)
    p, t = draw(48, 13, True)
    q, r = code(x).numpy(), code(p).numpy()
    result = triples(t, r, linear(q, y, r), t)
    assert np.all(result["rule_signed"] == 1) and np.all(result["rule_vol"] == 1)
    assert (
        result["cos_signed"][result["clash"] > 0]
        + result["cos_vol"][result["clash"] > 0]
        == 1
    ).all()


def test_same_turn():
    x = tape(3, 36)
    a = [clean(x[:, i : i + 512]) for i in range(8)]
    qs = code(torch.cat(a)).numpy().reshape(8, 3, 512, 4)
    v = pricescore(Model(), qs[0], (a, qs, []))
    assert v["stable"].shape == (3,) and (v["false"] <= 1).all()


def test_clock_and_bound():
    v = np.ones((10, 8))
    v[1::2, 5] = -1
    x = as_scores(v)
    assert x[:, 6].mean() == 0.75 and x[:, 5].sum() == 5
    m = np.empty(512 * 12, dtype=[("m", "<i4"), ("x", "<f8", 7)])
    m["m"] = np.arange(len(m))
    m["x"] = np.exp(np.random.default_rng(24).normal(size=m["x"].shape) * 0.001)
    ids = np.zeros(6, dtype=int)
    start = np.arange(6) * 512
    a, b = reference(m, start, ids)
    u, count = exam(m, start + 512 * 6, ids, a, b)
    assert u.shape == (2, 8) and count == 0 and np.isfinite(u).all()
    assert boot({"ones": np.ones(20)})["ones"] == [1, 1, 1]


def test_four_arm_plumbing(tmp_path, monkeypatch):
    from src.screen import fit
    from src.evaluation import synthetic
    from src.compare import summarize

    for key, v in dict(
        steps=32,
        monitor=[0, 32],
        legacy=12,
        hidden_triples=16,
        clean_triples=128,
        calibration=32,
        batch=3,
    ).items():
        monkeypatch.setitem(CFG, key, v)
    torch.set_num_threads(2)
    fit(tmp_path, synthetic(), 79)
    out = summarize(tmp_path, 79)
    assert out["context/cos_conflict_both"] == [0.0, 0.0, 0.0]
