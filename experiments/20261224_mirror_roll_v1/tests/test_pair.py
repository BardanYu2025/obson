import torch
from src.net import State, unit, legal, label
from src.series import candles, events
from src.paired import (
    mirror,
    paired,
    fresh_cross,
    regroup,
    overlap,
    select_heads,
    questions,
    sliding,
    score_path,
    reconstruct,
)
from src.audit import digest, gradients
from src.market import summary

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)


def test_reflection():
    g = torch.Generator().manual_seed(298)
    for x in (candles(g, 33, 512)[0], events(g, 16, 32)):
        m = mirror(x)
        assert torch.equal(mirror(m), x) and torch.equal(legal(m), m)
        assert torch.equal(unit(x), unit(m))
        assert torch.equal(label(m), -label(x).flip(1))
        assert (m[:, :, 1].argmax(1) == x[:, :, 2].argmin(1)).all()


def test_matching():
    g = torch.Generator().manual_seed(875)
    q = events(g, 16, 32)
    x, _ = candles(g, 1, 512)
    init = set()
    for arm in "JDMP":
        torch.manual_seed(873)
        model = State("P" if arm == "P" else "J")
        init.add(digest(model))
        v = paired(q, arm)
        assert v[:8].equal(q[:8]) and v.shape == q.shape
        assert v[8:].equal(dict(M=mirror(q[:8]), D=q[:8]).get(arm, q[8:]))
        p, r = model.losses(x, v)
        grad = gradients(model, p, r)
        assert grad["price"] > 0 and (grad["query"] > 0) == (arm != "P")
    assert len(init) == 1


def test_same_local_distribution():
    x, t = candles(torch.Generator().manual_seed(782), 8, 576)
    f, g = regroup(x[:, :512])
    from collections import Counter

    for u, v in zip(f, g):
        for idx in range(0, 512, 128):

            def hist(q):
                a = q[idx : idx + 128]
                return Counter(tuple(z) for z in (a - a[:, :1]).tolist())

            assert hist(u) == hist(v)
    assert torch.equal(f[:, :, 3][:, 127::128], g[:, :, 3][:, 127::128])
    for a in [f, g, x]:
        torch.testing.assert_close(
            torch.from_numpy(summary(a[:, :512].double().numpy())).float(),
            a[:, :512].abs().flatten(1).amax(1) / unit(a[:, :512]),
        )


@torch.no_grad()
def test_shift():
    x, t = candles(torch.Generator().manual_seed(811), 8, 576)
    for k in [1, 64]:
        a = x[:, :512] / t[:, :, None]
        b = x[:, k : k + 512] / t[:, :, None]
        assert overlap(x, a, b, t, k)["all"]["both"] == 1.0
        b[:, 0, 3] += 0.5
        v = overlap(x, a, b, t, k)
        assert (
            v["first"]["lost"] == 8
            and v["interior"]["lost"] == 0
            and v["first"]["drift"] == 0.5
        )
        model = State("J")
        y, z, u = reconstruct(model, x[:, k : k + 512], t)
        assert (u[:, 0, 0] == 0).all()
        torch.testing.assert_close(
            y * t[:, :, None] - x[:, k : k + 1, :1],
            model.decode(z.clone())[0],
            rtol=1e-5,
            atol=1e-5,
        )
    assert sliding(model, x, t)["1"]["interior"]["count"] == 8 * 510
    assert len(score_path(model, x[:, :512], t)["price"]) == 2


@torch.no_grad()
def test_intervention():
    m = State("J")
    heads, _ = select_heads(m)
    f = questions(m, 16, heads)
    assert 0 <= f["both"] <= 96
    for n in [16, 512]:
        x = fresh_cross(n)
        for q, s in ((x, 0), (mirror(x), 1)):
            t = label(q)[:, s].reshape(-1, 4)
            assert torch.equal(t, t[:, :1] * torch.tensor([[1, -1, -1, 1]]))
            torch.testing.assert_close(
                unit(q).reshape(-1, 4), unit(q)[::4, None].expand(-1, 4), rtol=0, atol=0
            )
    assert abs(questions(State("P"), 16, None)["low"]["direct"]["signed_gain"]) < 1e-4


@torch.no_grad()
def test_oracle_intervention_matches_forward():
    from src.paired import trace
    import torch.nn.functional as F

    q = fresh_cross(16)[:16]
    for side in (0, 1):
        x = mirror(q) if side else q
        m = State("J")
        m.gates.fill_(0.15)
        z = m.encode(x)
        t = label(x)[:, side]
        out = m.predict(z)[:, side] * z[:, 2]
        head = 1
        ans = trace(m, x, z, out, side, head, t)

        def intervene(module, inputs, logits):
            idx = (x[:, :-1, 1 + side] * (1 - 2 * side)).argmax(1)
            logits[:, :, head] = F.one_hot(idx, 15).float() * 1e3
            return logits

        handle = m.key.register_forward_hook(intervene)
        v = m.predict(m.encode(x))[:, side] * z[:, 2]
        handle.remove()
        assert abs(float((v / t).mean()) - ans["forced_gain"]) < 2e-5
        assert abs(float((v / t - 1).abs().mean()) - ans["forced_error"]) < 2e-5


def test_first_probe():
    from src.paired import first_check, first_columns

    x, t = candles(torch.Generator().manual_seed(444), 12, 512)
    z = torch.randn(12, 4096)
    z[:, 2] = unit(x)
    z[:, 3:6] = x[:, 0, 1:] / z[:, 2:3]
    coef = torch.eye(6, 3, dtype=torch.float64)
    p = first_check(z, coef, x, t, x / t[:, :, None])
    assert p["before"] == p["after"] == 12 and p["probe_mae"] < 1e-5
    known = first_columns(z)
    z[:, 8:] = 0
    assert torch.equal(known, first_columns(z))
