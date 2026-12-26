"""Artificial prices and random parameters only. No local market model execution."""

import io
import json
import tarfile
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from src import cli, price, semantic, verify
from src.delivery import package
from src.design import match, scale
from src.frozen import fingerprint, restore, unchanged
from src.identity import CFG, ROOT, sha, stamp
from src.inference import decode, encode_batch
from src.location import LAYERS, alter, compare, trace
from src.model import Model
from src.probes import report, weight_matrix

torch.set_num_threads(2)


def fake(n):
    rng = np.random.default_rng(982)
    a = 10000 + rng.integers(-15, 16, size=(n, 512, 2))
    s = np.arange(n) % 4
    a[:, 0, 0] = 10000
    a[:, 255, 1] = 10001 - 2 * (s // 2)
    a[:, 256, 0] = 10000
    a[:, -1, 1] = 10001 - 2 * ((np.arange(n) // 4) % 2)
    q = np.stack([a[:, :, 0], a.max(2) + 2, a.min(2) - 2, a[:, :, 1]], -1).astype("f8")
    for start in (8, 496):
        b = q[:, start : start + 8]
        b[:] = [10000, 10002, 9998, 10000]
        b[:, 1, 1] = 10008
        b[:, 5, 2] = 9990
    q[np.arange(n), 40 + 60 * (s % 2), 1] = 10060
    q[np.arange(n), 100 - 60 * (s % 2), 2] = 9940
    return q


def blob(obj):
    b = io.BytesIO()
    torch.save(obj, b)
    return b.getvalue()


def test_roundtrip_and_taps(monkeypatch):
    torch.manual_seed(873)
    net = Model().requires_grad_(False).eval()
    q = fake(1)
    z = encode_batch(net, q)
    p = decode(net, z)
    assert z.shape == (1, 4096)
    y, t = alter(q, np.ones(1), 75, 1)
    d, v, s = trace(net, q, y)
    assert len(LAYERS) == v.shape[1] and np.isfinite(s).all()
    zz = encode_batch(net, np.concatenate([q, y]))
    a, b = np.split(decode(net, zz), 2)
    np.testing.assert_allclose(d, b - a, atol=1.0e-8)
    np.testing.assert_allclose(
        v[:, LAYERS.index("content")],
        np.linalg.norm(zz[:1, 3:] - zz[1:, 3:], axis=1),
        rtol=1.0e-5,
    )
    assert np.all(
        np.diff(v[:, LAYERS.index("time") : LAYERS.index("expanded") + 1], axis=1)
        < 1.0e-4
    )
    f = fingerprint(net)
    monkeypatch.setitem(verify.PARENTS["arms"]["873-A"], "init", f)
    proof = dict(
        seed=873,
        file={},
        weights=f,
        q=torch.tensor(q),
        witness={"record": torch.tensor(z), "price": torch.tensor(p)},
    )
    got = {
        "public.pt": blob(net.state_dict()),
        "proof.pt": blob(proof),
        "latest.json": b'{"stamp":{}}',
    }
    left, right, rec = restore("873-A", got, q, torch.device("cpu"))
    unchanged(left, right, rec)
    assert all(not par.requires_grad for par in left.parameters())
    left.end.add_(1)
    with pytest.raises(ValueError):
        unchanged(left, right, rec)


def test_matching_and_shift():
    rows = [[p] for p in ("a", "a", "b", "a")]
    ids = match(
        rows, rows, np.array([1.0, 2.0, 100.0, 0.0]), np.array([1.01, 1.94, 1.0, 5.0])
    )
    assert sorted(ids.tolist()) == [[0, 0], [1, 1]]
    q = np.concatenate([fake(2), fake(2)[:, :1]], axis=1)
    x = q[:, :512].copy()
    x[:, 75, 1] += 1.0
    z = compare(q, x, q[:, 1:])
    assert np.flatnonzero(z[0].any((1, 2))).tolist() == [74]
    assert z[:, 74, 0, 1].min() > 0 and (z[:, :, 1] == 0).all()
    t = np.ones(2)
    for field in range(4):
        y, amount = alter(x, t, 75, field)
        assert (np.count_nonzero(x - y, axis=(1, 2)) == 1).all()
        assert (np.abs(amount) == 1).all()
    x[:, 75] = 10000.0
    assert not alter(x, t, 75, 0)[1].any()
    assert (scale(x) > 0).all()


def test_matched_price_and_turns(monkeypatch, tmp_path):
    q = fake(24)
    t = np.ones(len(q))
    t[0] = 0
    p = q.copy()
    p[:, 75, 1] += 1.0
    v, _, _, err = price.metrics(q, p, t)
    np.testing.assert_allclose(v[:, 1], 1 / 512)
    np.testing.assert_allclose(v[:, 3], 1 / 256)
    assert np.isnan(v[0, 6])
    truth = np.array([[1.0, 1.0, 1.0, 1.0, 1.0]])
    pred = truth + np.array([0.0, 0.01, -0.01, 0.01, 0.0])
    assert price.turn_summary(price.turns(truth, pred))["false"] == 1.0
    assert price.turn_summary(price.turns(truth, np.rint(pred)))["false"] == 0.0
    rows = [["a", "b", i, i % 4, 512, 1] for i in range(len(q))]

    def arrays(rs):
        ids = [r[2] for r in rs]
        return q[ids], t[ids]

    data = SimpleNamespace(
        full={(s, 1): rows for s in ("train", "development")}, arrays=arrays
    )
    monkeypatch.setattr(price, "read_batch", lambda net, x: dict(model=x.copy()))
    buf = io.BytesIO()
    np.savez(
        buf,
        ids=np.arange(24),
        blocks=np.arange(24) % 4,
        ticks=t,
        mae=np.zeros((24, 3)),
        per=np.ones((24, 5)),
    )
    a = price.prices(
        None,
        data,
        1,
        dict(pairs=np.repeat(np.arange(24)[:, None], 2, axis=1)),
        buf.getvalue(),
        tmp_path,
    )
    json.dumps(a, allow_nan=False)
    assert a["gaps"]["mae_bp"]["development_minus_train"] == 0
    assert a["development"]["matched"]["grid_n"] == 23


def test_quartet_and_controls(tmp_path, monkeypatch):
    monkeypatch.setitem(CFG, "epochs", 2)
    monkeypatch.setitem(CFG, "probe_seeds", [71])
    rng = np.random.default_rng(587)
    rows = [["p" + str(j % 5), "c", j, j // 8, 512, 1] for j in range(64)]

    def sample(quartet):
        q, d, a = semantic.make(fake(64), rows, quartet)
        for key in ("learned", "initial", "raw", "normalized"):
            d[key] = rng.standard_normal((len(q), 4093), dtype="f4")
        d["decoded"] = d["y"].copy()
        return d

    for is_pair in [False, True]:
        left, right = sample(is_pair), sample(is_pair)
        w = weight_matrix(left["y"], left["cell"])
        assert np.allclose(w.mean(0), 1)
        if is_pair:
            y = left["y"]
            np.testing.assert_array_equal(y[:, 0], y[:, 1] * y[:, 2])
            assert not y.reshape(-1, 4, 3).sum(1).any()
            assert report(np.zeros_like(y), y, left["cell"], True)["all_four"] == 0.0
            assert report(y, y, left["cell"], True)["both_facts"] == 1.0
        res = semantic.run_heads(left, right, is_pair, torch.device("cpu"), tmp_path)
        json.dumps(res, allow_nan=False)
        assert len(res["heads"]) == 3
        if is_pair:
            assert res["decoded"]["all_four"] == 1.0


def test_resume_and_delivery(tmp_path):
    def run(d):
        (d / "scores").write_bytes(b"test")
        return dict(example=1)

    assert cli.stage(tmp_path, "arm", "abc", run) == cli.stage(
        tmp_path, "arm", "abc", None
    )
    f = tmp_path / "arm/scores"
    receipt = package(tmp_path / "archive.tar.gz", {"arm/scores": f})
    assert receipt["sha256"] == sha(tmp_path / "archive.tar.gz")
    f.write_bytes(b"wrong")
    with pytest.raises(ValueError):
        cli.stage(tmp_path, "arm", "abc", None)
    with pytest.raises(ValueError):
        cli.stage(tmp_path, "arm", "abc2", None)


def test_fake_export(monkeypatch, tmp_path):
    src = tmp_path / "fake.tar.gz"
    b = {
        "proof.pt": b"packed",
        "start.pt": b"w",
        "public.pt": b"packed",
        "latest.json": b'{"step":17661}',
        "step-17661.pt": b"ckpt",
    }
    meta = dict(files={"src/model.py": sha(ROOT / "src/model.py")})
    b["code/release.json"] = json.dumps(meta).encode()
    h = verify.signature(b["code/release.json"])["sha256"]
    b["code/publication.json"] = json.dumps(dict(commit="xyz", release=h)).encode()
    b["plan.json"] = json.dumps(
        dict(steps=17661, orders="abc", starts={"873": {"init": {"A": "f"}}})
    ).encode()
    ph = verify.signature(b["plan.json"])
    b["plan-receipt.json"] = json.dumps(ph).encode()
    with tarfile.open(src, "w:gz") as tar:
        for key, v in b.items():
            t = tarfile.TarInfo(key)
            t.size = len(v)
            tar.addfile(t, io.BytesIO(v))
    monkeypatch.setattr(verify, "archive", lambda arm: src)
    refs = {
        "873-A": dict(
            export=dict(**stamp(src), members=len(b)),
            init="f",
            start=verify.signature(b["start.pt"]),
        )
    }
    monkeypatch.setattr(
        verify,
        "PARENTS",
        dict(arms=refs, commit="xyz", release=h, plan=ph, orders="abc"),
    )
    assert verify.contents("873-A")["public.pt"] == b"packed"
    src.write_bytes(b"invalid")
    with pytest.raises(ValueError):
        verify.contents("873-A")


def test_matched_shift_sign(monkeypatch, tmp_path):
    from src import location

    q = np.concatenate([fake(32), fake(32)[:, :1]], axis=1)
    tape = np.zeros((len(q) * 513, 5), dtype="i8")
    tape[:, 1:] = (q.reshape(-1, 4) * 1.0e4).astype("i8")
    tape[np.arange(32) * 513, 1] = 99990000
    tape[np.arange(32) * 513 + 1, 1] = 100000000
    rows = [["p", "c", j * 513, j // 4, 512, 1] for j in range(32)]
    data = SimpleNamespace(
        full={(tag, 1): rows for tag in ("train", "development")}, tape=tape
    )

    def read(net, x):
        model = x.copy()
        model[x[:, 0, 0] != 9999, 75, 1] += 1.0
        return dict(model=model)

    monkeypatch.setattr(location, "read_batch", read)
    monkeypatch.setattr(location, "impulses", lambda *args: {})
    subs = {
        p + "_" + tag: np.arange(32)
        for p in ("tick", "shift")
        for tag in ("train", "development")
    }
    r = location.position(None, data, 1, subs, tmp_path)
    assert r["train"]["shift"]["76_vs_77"]["pinned_only"] == 32
    assert r["train"]["shift"]["shift_minus_original"][
        "shared_511_miss"
    ] == pytest.approx(1 / 511)
    assert r["excess_shift_penalty"]["shared_511_miss"]["train_minus_development"] == 0
    json.dumps(r, allow_nan=False)


def test_positive_and_additive_controls():
    from src.probes import fit, predict

    f = np.tile([[-1, -1], [1, -1], [-1, 1], [1, 1]], (128, 1))
    y = semantic.combine(f)
    x = semantic.control_inputs(dict(y=y))
    assert semantic.geometry(x)["relative_interaction"] == [0.0, 0.0, 0.0]
    addr = np.zeros((len(y), 32), dtype="f4")
    for kind in ["linear", "mlp", "transformer"]:
        model = fit(kind, 71, torch.device("cpu"), x, y, np.ones_like(y), addr)
        scores = predict(model, x, addr)
        v = report(scores, y, y, True)
        assert v["both_facts"] == 1
        assert v["all_four"] == (0 if kind == "linear" else 1)


def test_isolated_sources(monkeypatch):
    # Deliberately wrong decoded quotes must not change features or targets.
    rng = np.random.default_rng(71)
    q = fake(48)
    rows = [["p" + str(j % 4), "c", j, j // 8, 512, 1] for j in range(len(q))]
    data = SimpleNamespace(full={("calibration", 1): rows}, arrays=lambda a: (q, None))

    def encode(net, x):
        z = np.zeros((len(x), 4096), np.float32)
        z[:, :3] = [512, 10000, 2]
        z[:, 3:] = net
        return z

    monkeypatch.setattr(semantic, "encode_batch", encode)
    monkeypatch.setattr(semantic, "decode", lambda net, z: rng.random((len(z), 512, 4)))
    for quartet in (False, True):
        x = semantic.extract(3.0, 7.0, data, "calibration", quartet)
        assert (x["learned"] == 3.0).all() and (x["initial"] == 7.0).all()
        np.testing.assert_allclose(x["normalized"], x["raw"] / 2)
        assert not np.array_equal(x["decoded"], x["y"])
