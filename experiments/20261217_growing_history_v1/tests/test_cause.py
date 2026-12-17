import numpy as np
import torch
import pytest
from src.targets import Tasks, views, place, truth, sample
from src.probes import (
    window,
    support_y,
    AT,
    TIMES,
    observations,
    reference,
    ask,
    fact,
    challenge,
    stats,
)
from src import run
from src.memory import MODES

torch.set_num_threads(2)


def test_all_queries_are_identical():
    x = observations(131, 5)
    original = ask(*fact(x), AT)
    ref = reference(x)
    for j in range(65):
        a, i = window(x, j, "right")
        b, k = window(x, j, "left")
        assert torch.equal(a, b)
        assert a.size(1) == (512 if j == 0 else 448 + j)
        for arm in ("left", "right", "fixed"):
            w, ix = window(x, j, arm)
            v, z = np.split(support_y(x, j, arm), 2, axis=1)
            for result in [
                ask(*fact(w), AT - (j if arm == "fixed" or j == 0 else 64)),
                ask(v, z, ix - 64),
            ]:
                for key in ("turn", "move", "size"):
                    np.testing.assert_array_equal(result[key], original[key])
    expected = np.tile(original["turn"][:, None, :], (1, len(TIMES), 1))
    assert (
        stats(
            ref,
            dict(
                t_turn=expected,
                t_size=ref["size"][:, None],
                t_move=ref["move"][:, None],
            ),
            "t",
        )["interior"]
        == 1
    )


def test_fixed_background_intervention():
    x = observations(22, 9)
    p = challenge(x)
    r, v = fact(p)
    assert (p[:9, :, 2:] == p[9:, :, 2:]).all()
    assert (r[:9].sum(1) - r[9:].sum(1)).max() < 0.0001
    mark = ask(r, v, AT)["turn"][np.arange(18), np.arange(18) % 9 % len(AT)]
    assert mark.tolist() == [1] * 9 + [-1] * 9


def test_causal_extent_and_blinding():
    torch.manual_seed(1262)
    x = observations(1019, 3)
    net = Tasks(d=16, heads=2)
    for left in (False, True):
        w, ix = window(x, 30, "left" if left else "right")
        vis = torch.ones(w.shape[:2], dtype=torch.bool)
        vis[:, 65:74] = False
        u, m, e = place(w, left, vis)
        answer = net.code((u, m, e), "left")
        u[~m] = 123.0
        assert torch.equal(net.code((u, m, e), "left"), answer)
        y = x.clone()
        y[:, :64] = 99.0
        y[:, 64, 0] = 48.0
        y[:, 542:] = 105.0
        changed, ix = window(y, 30, "left" if left else "right")
        assert torch.equal(w, changed)


@pytest.mark.parametrize("mode", MODES)
def test_delta(mode):
    items = sample(np.random.default_rng(321), 3, 2)
    for length in (64, 97, 447, 449, 512):
        a, b, c, m = views((*items[:3], length), mode)
        change = truth(b).double().sum(1) - truth(a).double().sum(1)
        rhs = truth(b)[:, -1].double()
        if mode != "fixed" and length == 449:
            assert len(a[0]) == 512
            rhs -= truth(a)[:, :64].double().sum(1)
            rhs[:, :2] -= a[:, 64, :1].double()
        elif mode != "fixed":
            assert torch.equal(a, b[:, :-1])
        else:
            rhs -= truth(a)[:, 0].double()
            rhs[:, :2] -= a[:, 1, :1].double()
        torch.testing.assert_close(change, rhs, rtol=1e-5, atol=1e-6)


def test_whole_worker_set(monkeypatch, tmp_path):
    monkeypatch.setattr(run, "BASE", tmp_path)
    monkeypatch.setattr(run, "SEEDS", (51,))
    monkeypatch.setattr(run, "STEPS", 3)
    monkeypatch.setattr(run, "ready", lambda n: "test")
    monkeypatch.setattr(
        run, "observations", lambda seed, n: observations(seed, 36 if n == 1152 else 12)
    )
    rows = [run.worker((51, m)) for m in MODES]
    d = run.collect(rows, reference(observations(119585, 12)))
    assert len(d["51"]["left-right"]) == 3
    assert run.witness()["error"] == 0
