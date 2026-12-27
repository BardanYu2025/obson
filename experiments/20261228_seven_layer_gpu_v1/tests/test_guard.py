"""No contract data, real checkpoints or CUDA. Local synthetic controls only."""

import io
import json
import tarfile
import numpy as np
import torch
import pytest
from src import cli, verify
from src.identity import CFG, ROOT, sha, stamp
from src.delivery import package
from src.frozen import fingerprint, restore, unchanged
from src.inference import encode_batch, decode, matrices
from src.model import Model
from src.readout import features, apply, expand, content, audit, LEARNED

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


def test_full_model_isolation(monkeypatch):
    torch.manual_seed(873)
    net = Model().requires_grad_(False).eval()
    q = fake(1)
    z = encode_batch(net, q)
    p = decode(net, z)
    view, p2, record, fresh = features(net, net, q)
    np.testing.assert_array_equal(z, record)
    np.testing.assert_array_equal(fresh, record)
    np.testing.assert_array_equal(p, p2)
    w = torch.randn(512, 2, dtype=torch.float64)
    weights = {k: w for k in LEARNED}
    scores = apply(view, weights, p)
    audit(z, matrices(net), w)
    for key in LEARNED:
        if key != "unpack":
            view[key] = torch.randn_like(view[key])
    np.testing.assert_array_equal(
        scores["unpack"], apply(view, weights, p * 2)["unpack"]
    )
    zz = z.copy()
    zz[:, :3] = [-1, 0, -100]
    isolated = expand(content(zz, torch.device("cpu")), matrices(net))
    torch.testing.assert_close(isolated, view["unpack"], rtol=0, atol=0)
    with pytest.raises(ValueError):
        expand(torch.tensor(z), matrices(net))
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


def test_sources():
    assert (
        sha(ROOT / "src/model.py")
        == "4755db704385fa07b6294e80100d499a565e7f6bd1cf0b8db67a89e8ce5f64c3"
    )
    assert (
        set(CFG["arms"]) == set(verify.PARENTS["arms"]) == {"873-A", "874-A", "873-B"}
    )
    assert CFG["fit_begin"] == 128 and CFG["fit_end"] == 384
    assert CFG["primary"] == ["873-A", "874-A"]
    assert CFG["arms"][1] == "873-B"
