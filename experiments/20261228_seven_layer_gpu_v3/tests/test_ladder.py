"""Synthetic failures for purge, membrane around the held-out time block, and fair comparisons."""

from types import SimpleNamespace
import numpy as np
import pytest
import torch
from src import readers, scaled, bank, ladder, skill
from src.horizon import SPEC
from src.tape import BLOCK
from src.identity import CFG


def tape(monkeypatch):
    monkeypatch.setitem(ladder.DESIGN, "small", 2)
    a = np.full((7000, 5), 10000, dtype=np.int64)
    a[:, 0] = np.arange(len(a))
    runs = [("a", "a11", 0, 1600), ("a", "a12", 1600, 2640)]
    rows = [
        (p, c, j, int(a[j + 511, 0]) // BLOCK)
        for p, c, t, e in runs
        for j in range(t, e - 511, 512)
    ]
    return SimpleNamespace(
        tape=a,
        train_runs=runs,
        rows=dict(train=rows, development=[("b", "b12", 6000, 0)]),
        fit_rows=[("b", "b11", 4000, 0)],
        future=dict(
            fit=np.array([[4000, *range(4511, 4527)]]),
            development=np.array([[6000, *range(6511, 6527)]]),
        ),
    )


def test_grid_and_purge(monkeypatch):
    p = tape(monkeypatch)
    p.bank = ladder.build(p)
    for h in (1, 5, 15):
        groups = [p.bank.fit[s][h] for s in ladder.SIZES]
        assert set(groups[0]) <= set(groups[1]) <= set(groups[2])
        assert np.diff(p.bank.ids[groups[2]]).min() == 64
    p.future["fit"][0, 0] = p.bank.spec["boundaries"][0]
    with pytest.raises(ValueError, match="reaches next split"):
        ladder.build(p)
    p = tape(monkeypatch)
    p.fit_rows[0] = ("b", "b11", 400, 0)
    with pytest.raises(ValueError, match="physical overlap"):
        ladder.build(p)
    p = tape(monkeypatch)
    p.future["development"][0, 0] = 4526
    with pytest.raises(ValueError, match="reaches next split"):
        ladder.build(p)


def test_no_crossing_contiguous_roll_or_break(monkeypatch):
    p = tape(monkeypatch)
    p.tape[522:, 0] += 90
    p.bank = ladder.build(p)
    y = ladder.labels(p)
    assert np.isfinite(y[5][0]).all() and np.isnan(y[15][0]).all()
    # The next contract starts exactly one minute later; its first bar is unavailable.
    end = np.flatnonzero(p.bank.ids == 1088)[0]
    assert all(np.isnan(t[end]).all() for t in y.values())
    p.tape[4000:, 1:] += 999
    for k, v in ladder.labels(p).items():
        np.testing.assert_array_equal(y[k], v)
    p.tape[513, 0] += 2
    with pytest.raises(ValueError, match="clock"):
        ladder.labels(p)


def test_cache_binding_and_metadata(monkeypatch, tmp_path):
    p = tape(monkeypatch)
    p.bank = ladder.build(p)
    p.arrays = lambda rows: (
        np.stack([p.tape[j : j + 512, 1:] for _, _, j, _ in rows]),
        None,
    )
    monkeypatch.setitem(ladder.DESIGN, "shard", 9)

    def encode(model, q):
        z = np.zeros((len(q), 4096), dtype="f4")
        z[:, :3] = [512, 888, 777]
        z[:, 3] = model
        return z

    monkeypatch.setattr(bank, "encode_batch", encode)
    store = bank.Bank(tmp_path, "bound", "873-A", p, 1, 2)
    use = p.bank.fit["medium"][1]
    for name, x in (("content", 1), ("initial", 2)):
        v = np.concatenate([a for sl, a in store.chunks(name, use)])
        assert v.shape == (len(use), 4093)
        assert (v[:, 0] == x).all() and not v[:, 1:].any()
    with pytest.raises(ValueError, match="other rows"):
        bank.Bank(tmp_path, "broken", "873-A", p, 1, 2)
    with pytest.raises(ValueError, match="training index"):
        list(store.chunks("content", use[::-1]))
    monkeypatch.setattr(bank, "encode_batch", lambda *a: pytest.fail("repeat encoding"))
    assert bank.Bank(tmp_path, "bound", "873-A", p, 1, 2).identity == store.identity
    target = tmp_path / "scratch/0/content.npy"
    target.write_bytes(target.read_bytes() + b"X")
    with pytest.raises(ValueError, match="mismatch"):
        bank.Bank(tmp_path, "bound", "873-A", p, 1, 2)


class Artificial:
    def __init__(self):
        self.x = np.random.default_rng(498).normal(size=(55, 7)).astype("f4")

    def chunks(self, name, index):
        yield slice(0, len(index)), self.x[index]


def simulate(test_change=False, audit_change=False, scale_change=False):
    rng = np.random.default_rng(88)

    def data(n):
        return {"content": rng.normal(size=(n, 7)).astype("f4")}

    def outcomes(n):
        return torch.tensor(
            np.column_stack(
                (np.eye(3)[rng.integers(0, 3, n)], rng.normal(size=n), rng.random(n))
            ),
            dtype=torch.float32,
        )

    n = 55
    cal, query = data(30), data(11)
    s = [torch.tensor(rng.normal(size=k), dtype=torch.float32) for k in (55, 30, 11)]
    y = outcomes(n)
    idx = torch.arange(30)
    mask = idx < 18
    held = idx >= 21
    check = outcomes(9)
    if audit_change:
        check[:, 3:] += 1000
        cal["content"][held.numpy()] *= 600
    if test_change:
        query["content"][1:] *= 888
    if scale_change:
        for v in s:
            v.mul_(20).add_(10)
        s[0][:3] += 10
    return scaled.one_source(
        Artificial(),
        np.arange(n),
        "content",
        cal,
        query,
        s,
        y,
        (mask, outcomes(18), held, check),
        torch.device("cpu"),
        1,
        torch.arange(n).flip(0),
    )


def test_change_independent_rows_and_embargoed_answers(monkeypatch):
    monkeypatch.setitem(ladder.DESIGN, "batch", 11)
    monkeypatch.setitem(ladder.DESIGN, "marks", [1, 2, 4, 8])
    first, info, weights = simulate()
    for m in ("content", "shuffle"):
        assert "32" in info[m]["same_updates"]
        assert info[m]["curve"][-1]["updates"] == 40
        for family in ("linear", "mlp"):
            for j, t in enumerate(info[m]["selected"][family]):
                chosen = min(
                    info[m]["curve"], key=lambda q: q[family]["calibration"][j]
                )
                assert chosen["epoch"] == t
    for changes in (
        dict(test_change=True),
        dict(audit_change=True),
        dict(scale_change=True),
    ):
        after, trace, params = simulate(**changes)
        assert trace["content"]["selected"] == info["content"]["selected"]
        for k, v in weights.items():
            if k.startswith("scale_") and changes.get("scale_change"):
                continue
            np.testing.assert_array_equal(params[k], v)
        for k, v in first.items():
            keep = 1 if changes.get("test_change") else len(v)
            np.testing.assert_array_equal(after[k][:keep], v[:keep])
        if changes.get("audit_change"):
            assert trace["content"]["forward_check"] != info["content"]["forward_check"]


def test_non_linear_and_linear_independent_gradients():
    for width in (0, 32):
        m = readers.Head(9, width, 793)
        with torch.no_grad():
            for p in m.parameters():
                p.uniform_(-0.4, 0.4)
        x = torch.randn(15, 9)
        y = m(x)
        y[:, 3].sum().backward()
        if width:
            assert m.first.grad[:, :width].count_nonzero() == 0
            assert m.first.grad[:, 2 * width :].count_nonzero() == 0
            assert m.first.grad[:, width : 2 * width].count_nonzero() > 0
        else:
            assert m.linear.grad[:, [0, 1, 2, 4]].count_nonzero() == 0


def test_global_cosine_ties_and_block_boundaries(monkeypatch):
    monkeypatch.setitem(SPEC, "neighbors", 4)
    x = torch.zeros(5000, 7)
    y = torch.arange(5000, dtype=torch.float32).view(-1, 1)
    q = x[:258].clone()
    q[:, 0] = 1
    x[[0, 4999], 0] = 1
    out = readers.neighbors(x, q, y, False, False)
    torch.testing.assert_close(out, torch.full_like(out, 2499.5), rtol=1e-4, atol=0.0)


def test_no_size_rescue_and_multiplicity(monkeypatch):
    monkeypatch.setitem(SPEC, "draws", 150)
    blocks = np.arange(60) % 24
    values = {k: np.ones(60) for k in (*scaled.ROUTES, "naive", "constant")}
    values["mlp_content"] *= 0.6
    for decisive, status in ((False, "descriptive"), (True, "incremental")):
        r = skill.compare("direction_1", values, blocks, readers.METHODS, decisive)
        assert r["tail"] == pytest.approx(0.05 / 18)
        assert r["checks"]["mlp_content"]["status"] == status
    values["mlp_initial"] *= 0.5
    assert (
        skill.compare("close_1", values, blocks, readers.METHODS, True)["checks"][
            "mlp_content"
        ]["status"]
        == "not_established"
    )
    assert CFG["primary"] == ["873-A", "874-A"]
