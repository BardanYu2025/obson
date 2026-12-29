from types import SimpleNamespace
import numpy as np
import torch
import pytest
from src import evaluate as ev
from src import bank, prices
from src.questions import labels
from src.identity import CFG, read, save
from src.delivery import package, unpack
from src.verify import targets
from src.inference import state_bytes, validate
from src.writer import write_record, recover_record


class Frozen(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(1), requires_grad=False)

    def record(self, q, lens, mats):
        return torch.nn.functional.pad(bank.raw(q), (3, 0))


def synthetic(count):
    u = np.random.default_rng(441).normal(size=(count, 512, 4)).cumsum(1) * 0.01 + 120
    u[:, :, 1] = u.max(2)
    u[:, :, 2] = u.min(2)
    return u


def test_scores_header_label_candidate_isolation(monkeypatch):
    monkeypatch.setattr(bank, "matrices", lambda m: None)
    # A linear toy encoder cancels under the four-term contrast. Mix halves so the
    # isolation assertion cannot pass by scoring every candidate as a tie.
    monkeypatch.setattr(ev, "written", lambda x, p: x + x * x.roll(192, -1))
    net = Frozen()
    w = SimpleNamespace(price=synthetic(9))
    z = net.record(torch.from_numpy(w.price), None, None).numpy()
    ids = np.arange(9).reshape(3, 3)
    keys = {k: None for k in [*CFG["modes"], "fixed", "ordered"]}
    r = ev.scores(net, w, z, ids, keys)
    assert np.count_nonzero(r["joint"]) >= 9
    z[:, :3] = np.nan
    q = ev.scores(net, w, z, ids, keys)
    for k in r:
        np.testing.assert_array_equal(r[k], q[k])
    np.testing.assert_array_equal(q["wrong"], q["joint"][:, :, ::-1])
    v = ev.scores(net, w, z, ids[:, [0, 2, 1]], keys)
    np.testing.assert_allclose(q["joint"], -v["joint"], atol=1e-10)
    w.price[ids[:, 1:]] *= np.linspace(1, 2, 512)[None, None, :, None]
    changed = ev.scores(net, w, z, ids, keys)
    np.testing.assert_array_equal(changed["joint"], q["joint"])
    assert not np.array_equal(changed["formula"], q["formula"])
    assert not np.array_equal(changed["raw_joint"], q["raw_joint"])


def test_margin_abstain():
    x = torch.ones(3, 7, 20)
    x[:, 0, 0] += 1e-7
    r, weak = ev.margin(x, x[:, 0], x[:, 1])
    assert weak.all() and (r == 0).all()
    assert (ev.win(r.numpy()) == 0.5).all()


def test_label_order_extrema():
    x = np.zeros((1, 3, 8, 4))
    x[:, :, :, 1] = 1
    x[:, :, :, 2] = -1
    x[:, :, 1, 1] = x[:, :, 5, 1] = 2
    x[:, :, 2, 2] = x[:, :, 6, 2] = -2
    x[:, 2, 4:] = x[:, 2, 4:][:, ::-1]
    out = labels(x, 8)
    assert out["truth"][0, 1] == 1
    assert out["equal"][0] and out["net"][0] == 0
    x[:, 2] = x[:, 1]
    assert labels(x, 8)["truth"][0, 1] == 0


def test_paired_precision_stop():
    g = np.arange(150)
    b = dict(product=g % 8, block=g % 15)
    m = np.ones((150, 3), bool)
    rows = {
        k: np.full((150, 3), 0.05)
        for k in [*ev.CONTROLS, "raw", "raw_joint", "formula", "net"]
    }
    rows["joint"] = np.full((150, 3), 0.6)
    score = ev.paired(b, m, rows)
    assert ev.decide(score, score)["pass"]
    adverse = ev.paired(b, m, dict(joint=1 - rows["joint"]))
    assert ev.decide(score, adverse)["status"] == "direction_dependent"
    m[59:, 0] = False
    low = ev.paired(b, m, rows)
    assert not ev.decide(low, score)["pass"]
    assert ev.decide(low, score)["status"] == "insufficient"


def test_paired_same_clusters():
    group = np.arange(320) % 22
    a = np.random.default_rng(1).normal(size=(320, 3))
    data = np.stack((a, -a), -1)
    q = ev.intervals(data, a < 1, group)
    np.testing.assert_allclose(q[0], -q[1, ::-1])


def test_report_on_empty_subsets(tmp_path):
    g = np.arange(8)
    b = dict(
        truth=np.ones((8, 3, 2)),
        product=g,
        block=g,
        held=g < 2,
        net=np.ones((8, 3)),
        nuisance=np.zeros((8, 3)),
        equal=np.zeros((8, 3), bool),
        dist=np.zeros((8, 3, 3)),
    )
    r = {
        n: np.zeros((8, 3, 2))
        for n in ["raw", "raw_joint", "formula", *ev.CONTROLS, "joint"]
    }
    r["rank"] = np.zeros(8)
    r["cos_joint"] = np.zeros(8)
    report = ev.summarize(b, r)
    save(tmp_path / "report.json", report)
    assert report["order_held"]["diagnosis"]["status"] == "insufficient"


def test_frozen_record_and_price_gate():
    x = torch.randn(4, 4096)
    x[:, :3] = torch.tensor([512, 4000, 2])
    p = (torch.zeros(4093), torch.ones(1), [])
    y = state_bytes(write_record(x, p))
    validate(y)
    torch.testing.assert_close(recover_record(torch.from_numpy(y), p), x)
    quotes = synthetic(4)
    tick = np.full(4, 0.01)
    assert prices.compare(quotes, quotes, quotes, tick)["passed"]
    bad = quotes.copy()
    bad[:, 12, 1] += 0.05
    assert not prices.compare(bad, quotes, quotes, tick)["passed"]


def test_verify_targets():
    for p in CFG["arms"]:
        wanted = targets(p)
        assert len(wanted) == 5 and any(k.endswith("bars.i8") for k in wanted)
        assert all(
            p in k or k.startswith("parent/inputs/") or k.startswith("run/long/")
            for k in wanted
        )
        assert sum("run/long/" in k for k in wanted) == 2


def test_delivery(tmp_path):
    p = tmp_path / "a.json"
    save(p, {"a": 32})
    rec = package(tmp_path / "test.tar.gz", {"proof/a.json": p})
    out = tmp_path / "new"
    out.mkdir()
    unpack(tmp_path / "test.tar.gz", rec, out)
    assert read(out / "proof/a.json") == {"a": 32}
    with pytest.raises(ValueError):
        unpack(tmp_path / "test.tar.gz", rec, out)
    with pytest.raises(ValueError):
        unpack(tmp_path / "test.tar.gz", dict(rec, sha256="wrong"), out)


def test_public_score_matches_pairwise():
    from src.use import direction, compare

    x = torch.randn(1, 7, 4093)
    w = np.random.default_rng(71).normal(size=(30, 4096)).astype(np.float32)
    w[:, :3] = [512, 120, 8]
    d, small = direction(x)
    assert not small.any()
    a, b = torch.from_numpy(w[:, 3:]).chunk(2)
    paired, _ = ev.margin(x.expand(15, -1, -1), a, b)
    for k in (0, 1):
        s = compare(d[k, 0].numpy(), w)
        np.testing.assert_allclose(
            s[:15] - s[15:], paired[:, k].numpy(), atol=1e-9, rtol=0
        )


def test_synthetic_clean_replay(monkeypatch, tmp_path):
    from src import replay, train, export, writer
    from src.frozen import fingerprint
    from src.bank import params

    monkeypatch.setattr(replay, "Model", Frozen)
    monkeypatch.setattr(replay, "setup", lambda replay: ("cpu", {}))
    monkeypatch.setattr(
        replay, "state_bytes", lambda x: x.detach().cpu().numpy().copy()
    )
    monkeypatch.setattr(replay, "decode", lambda net, x: x[:, 3:7])
    f = Frozen()
    net, optim = train.fresh(writer.Axis(19, 11).state_dict(), "cpu")
    z = torch.randn(8, 22)
    norm = writer.standardize(z[:, 3:])
    sample = (torch.randn(3, 4, 8, 19), torch.randn(3, 2, 4, 4))
    history = [train.update(net, optim, norm, sample, "joint", i) for i in range(2)]
    train.checkpoint(tmp_path / "joint", "pilot", net, optim, norm, history, {})
    frozen = params(net.state_dict(), norm, "cpu")
    train.update(net, optim, norm, sample, "joint", 2)
    export.witness(
        tmp_path,
        f,
        z,
        {},
        dict(trained=fingerprint(f)),
        {"joint": frozen},
        (sample, train.states(net, optim, 3)),
    )
    train.store(tmp_path / "public.pt", f.state_dict())
    replay.main(tmp_path, tmp_path / "public.pt")
    assert read(tmp_path / "fresh.json")["ok"]


def test_physical_bank_mapping(monkeypatch):
    from src.questions import schedule

    order = schedule(874)
    n = 24012
    prefix = order[:125].ravel()
    perm = np.r_[prefix, np.setdiff1d(np.arange(n), prefix)]
    mapped = np.argsort(perm)[order]
    assert np.array_equal(perm[mapped], order)
    assert np.array_equal(mapped[:4].ravel(), np.arange(768))
    # Exercise the real tensor shapes, including the raw comparison, on synthetic bars.
    monkeypatch.setattr(bank, "matrices", lambda m: None)
    q = synthetic(192)
    z = Frozen().record(torch.from_numpy(q), None, None).numpy()
    b = bank.Bank.build(Frozen(), q, z)
    x, t = b.sample(mapped[0])
    y, v = b.sample(mapped[0], True)
    assert x.shape == y.shape == (3, 32, 8, 4093)
    assert t.shape == v.shape == (3, 2, 32, 32)
    torch.testing.assert_close(x, y, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(t, v, rtol=0, atol=0)
    monkeypatch.setattr(
        bank,
        "encode_queries",
        lambda *a: (_ for _ in ()).throw(ValueError("candidate reencoded")),
    )
    b.sample(mapped[0])
