import torch
from src.path import four_point, questions, Reader, payload, rows, loss
from src.scenes import cases, mirror, stream, walk
from src.net import State, legal, unit
from src.study import cross_scores, rule
from src.identity import CFG

torch.set_num_threads(1)


def test_factorization():
    g = stream(10351)
    u = torch.randn(3, 16, 8, generator=g, dtype=torch.float64)
    a = four_point(u, False)
    i, k, t = u[:, :-2, None], u[:, None, 1:-1], u[:, -1:, None]
    torch.testing.assert_close(a, ((t - k) * (k - i)).sum(-1))
    torch.testing.assert_close(
        a, ((t - i) ** 2).sum(-1) / 4 - ((k - (t + i) / 2) ** 2).sum(-1)
    )
    torch.testing.assert_close(
        four_point(u, True), (-(k - t).square().sum(-1)).expand_as(a)
    )
    assert four_point(u + 10, False).allclose(a)


def test_oracle_and_nontrivial():
    for n in (16, 512):
        for b in (-4, 0, 4):
            q = cases(n, b, 4)
            for side, x in enumerate((q, mirror(q))):
                assert torch.equal(x, legal(x)) and (x[:, 0, 0] == 0).all()
                assert torch.equal(
                    unit(x).reshape(-1, 4), unit(x)[::4, None].expand(-1, 4)
                )
                ix, kx = questions(x)
                result = cross_scores(rule(x), x, side)
                assert result["position"] == result["hard"]["precise"] == 4
                a = four_point(x[:, 1:, 3:4], False)
                a = a.masked_fill(torch.ones_like(a).tril(-1).bool(), -torch.inf)
                assert (a.argmax(2).gather(1, ix[:, side : side + 1])[:, 0] + 1).equal(
                    kx[:, side]
                )
                assert (ix[::4, side] == ix[2::4, side]).all()
                assert (kx[::4, side] != kx[2::4, side]).all()


def toy(n=16):
    torch.manual_seed(7)
    m = State("J").eval()
    x = walk(stream(44), 12, n)
    z = m.encode(x).detach()
    w = torch.randn(9, 4)
    return x, z, w


def test_only_state():
    x, z, w = toy()
    m = Reader("G")
    a = m(z, w)
    x.zero_()
    z[:, 1:8] = -3
    z[:, 128:] = 1000
    b = m(z, w)
    assert torch.equal(a["d"], b["d"]) and torch.equal(a["hard"][1], b["hard"][1])
    assert (a["i"] < a["k"]).all() and (a["k"] < 14).all()
    assert torch.allclose(a["marginal"].sum(-1), torch.ones(12, 2))


def test_label_indexing():
    x = walk(stream(10111), 7, 64)
    for a in (x, mirror(x)):
        it, kt = questions(a)
        c, b = payload(a[:, 1:], it, kt)
        for j, u in enumerate(a.tolist()):
            for side in (0, 1):
                i = max(range(1, 62), key=lambda i: u[i][1 + side] * (1 - 2 * side))
                k = min(
                    range(i + 1, 63),
                    key=lambda k: abs(u[k][3] - (u[i][3] + u[-1][3]) / 2),
                )
                assert (i, k) == (int(it[j, side]) + 1, int(kt[j, side]) + 1)
                assert c[j, side] == u[i + 1][3]
                assert abs(float(b[j, side]) - (u[k + 1][3] - u[k + 1][0])) < 1e-5


def test_initial_geometry_and_derivatives():
    x, z, w = toy(32)
    outputs = []
    for a in CFG["variants"]:
        torch.manual_seed(99)
        m = Reader(a)
        f = m(z, w)
        if a != "E":
            outputs.append(f["d"])
        loss(f, x, z, a).backward()
        assert all(torch.isfinite(p.grad).all() for p in m.parameters())
        assert bool(m.time.grad.norm() > 0) == (a in "TEGL")
        assert bool(m.price.grad.norm() > 0) == (a in "VEGL")
    assert all(torch.equal(f, outputs[0]) for f in outputs)


def test_soft_equals_joint():
    x, z, w = toy()
    f = Reader("G")(z, w)
    joint = f["a"].softmax(-1)[:, :, :, None] * f["d"].softmax(-1)[:, None, :, :]
    v = torch.nn.functional.pad(rows(z), (0, 1), value=1.0) @ w
    c, b = v[:, :, 3], v[:, :, 3] - v[:, :, 0]
    torch.testing.assert_close(
        (joint * c[:, None, 1:-1, None]).sum((2, 3)), f["soft"][0]
    )
    torch.testing.assert_close((joint * b[:, None, None, 2:]).sum((2, 3)), f["soft"][1])


def test_score_and_prohibited_address():
    from src.study import predict, score

    x, z, w = toy()
    out = predict(Reader("G"), z, w)
    met = score(out, x)
    assert 0 <= met["target_weight"] <= met["winner_weight"]
    # No time leakage when values of the selected first anchor change in a row-only model.
    x = cases(32, 4, 4)
    m = State("P")
    z = m.encode(x)
    v = Reader("E")
    w = torch.randn(9, 4)
    d = v(z, w)["d"]
    i, _ = questions(x)
    r = d[torch.arange(len(x)), i[:, 0]]
    assert torch.equal(r[::4], r[2::4])
