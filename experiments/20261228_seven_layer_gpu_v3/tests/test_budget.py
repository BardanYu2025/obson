"""Synthetic paired perturbations and replay. No market data or parent weights."""

from types import SimpleNamespace
import numpy as np
import pytest
import torch
from src import budget, cost, readers, contrast, horizon

CPU = torch.device("cpu")


def tiny(monkeypatch):
    monkeypatch.setitem(budget.DESIGN, "batch", 8)
    monkeypatch.setitem(budget.DESIGN, "width", 4)
    monkeypatch.setitem(budget.DESIGN, "marks", [1, 2, 3])
    monkeypatch.setitem(budget.SPEC, "early", 1)
    monkeypatch.setitem(budget.SPEC, "epochs", [1, 2, 3])


def test_locked_work():
    for h, marks in zip(
        (1, 5, 15),
        [(48, 576, 2304, 9216), (48, 550, 2200, 8800), (48, 485, 1940, 7760)],
        strict=True,
    ):
        n = budget.SPEC["expected"][str(h)]["large"]["n"]
        steps, sizes = budget.layout(n)
        assert marks == steps and sum(sizes) == 16 * n
        assert sizes[-1] == n % 512 and all(1 <= a <= 512 for a in sizes)
    assert cost.counts() == (734800, 1933200)


@pytest.mark.parametrize("n", [8, 9, 13, 21, 26, 37])
def test_every_batch(monkeypatch, n):
    tiny(monkeypatch)
    seq, info = budget.stream(n, 37, 1, CPU)
    assert torch.equal(seq, budget.stream(n, 37, 1, CPU)[0])
    assert [m["examples"] for m in info["marks"]] == [8, 37, 74, 111]
    for p in seq.split(n):
        assert len(torch.unique(p)) == len(p)
    for epoch in seq.split(37):
        assert [len(torch.unique(p)) for p in epoch.split(8)] == [8, 8, 8, 8, 5]
    q = seq.numpy().copy()
    q[0] = q[1]
    with pytest.raises(ValueError, match="repeated row"):
        budget.inspect(q, n, 37, 1)
    if n == 9:
        q = seq.numpy().copy()
        j = n + np.where(q[n : 2 * n] == q[n - 1])[0][0]
        q[n], q[j] = q[j], q[n]
        with pytest.raises(ValueError, match="duplicate"):
            budget.inspect(q, n, 37, 1)


def test_partial_edges_and_holes():
    ids = np.arange(0, 2304, 64)
    bank = SimpleNamespace(
        ids=ids,
        fit={"medium": {1: np.array([0, 8, 24])}, "large": {1: np.arange(len(ids))}},
    )
    # The gap and partial last window cannot supply a dense observation.
    dense = budget.interior(bank, 1)
    np.testing.assert_array_equal(dense, [*range(9), 24])
    bank.fit["large"][1] = bank.fit["large"][1][1:]
    with pytest.raises(ValueError, match="lost"):
        budget.interior(bank, 1)


def fake():
    g = torch.Generator().manual_seed(745)

    def make(n):
        x = torch.randn(n, 9, generator=g)
        y = torch.randn(n, 5, generator=g)
        y[:, :3] = y[:, :3].softmax(-1)
        return x, y

    return *make(37), *make(21), *make(12), make(31)[0]


def test_exact_original_and_snapshot_trajectory(monkeypatch):
    tiny(monkeypatch)
    x, y, a, b, later, z, q = fake()
    old = readers.fit(x, y, a, b, 5)
    expected = readers.predict(old, q)
    snaps = {}
    new = readers.fit(
        x, y, a, b, 5, schedule=budget.stream(len(x), len(x), 5, CPU), snapshots=snaps
    )
    answers, _, _ = readers.fixed_predictions(new, snaps, x, y, a, b, later, z, q)
    assert new[-1] == old[-1]
    for i, method in enumerate(readers.METHODS[:2]):
        for epoch in [1, 2, 3]:
            for k, v in snaps[5 * epoch][i].items():
                assert torch.equal(v, old[1][method, epoch][k])
        for j, col in enumerate([0, 0, 0, 1, 2]):
            best = old[-1]["selected"][method][col]
            assert torch.equal(answers[method][best][:, j], expected[0][method][:, j])
    actual = readers.predict(new, q)
    for left, right in zip(expected, actual, strict=True):
        for name in left:
            np.testing.assert_array_equal(left[name], right[name])


def test_no_selection_or_evaluation_feedback(monkeypatch):
    tiny(monkeypatch)
    x, y, a, b, later, z, q = fake()
    x, y = x[:13], y[:13]

    def run(b, z, query):
        snaps = {}
        result = readers.fit(
            x,
            y,
            a,
            b,
            1,
            schedule=budget.stream(len(x), 37, 1, CPU),
            snapshots=snaps,
            fixed_only=True,
        )
        assert not result[1] and not result[-1]
        return readers.fixed_predictions(result, snaps, x, y, a, b, later, z, query)

    u, m, s = run(b, z, q)
    altered = q.clone()
    altered[0] *= 1000
    v, n, t = run(b.roll(1, 0), z.roll(1, 0), altered)
    assert m != n
    for kind in u:
        for x1, x2 in zip(u[kind], v[kind], strict=True):
            assert torch.equal(x1[1:], x2[1:])
    for k in s:
        np.testing.assert_array_equal(s[k], t[k])


def test_attribution_identity(monkeypatch):
    monkeypatch.setitem(horizon.SPEC, "draws", 60)
    steps = (48, 576, 2304, 9216)
    scores = {}
    for j, k in enumerate(budget.POOLS):
        for i, t in enumerate(steps):
            for name in contrast.NAMES:
                base = 200 - 3 * i - 5 * j
                if name.endswith("_content"):
                    base -= j + i * (1 + j)
                scores[k, t, name] = np.full((30, 1), base)
    result = contrast.effects("873-A", "direction_1", 0, scores, np.arange(30), steps)

    def gain(effect, dest, control="self"):
        (row,) = [
            r
            for r in result
            if r["effect"] == effect
            and r["reader"] == "linear"
            and r["features"] == "content"
            and r["to_step"] == dest
            and r["relative_to"] == control
        ]
        assert row["lower"] == row["gain"] == row["upper"] and row["qualified"]
        return row["gain"]

    for i, t in enumerate(steps):
        assert gain("density", t) == 6 + i and gain("history", t, "raw") == i + 1
        assert gain("density", t) + gain("additional_origins", t) == gain("combined", t)
    assert len(result) == 36 * 34


def test_preflight_large_arm_replay():
    assert cost.parity(CPU)["legacy_matches"] is True
