"""Immutable prior exports. Do not execute any archived code or resume its optimizers."""

import hashlib
import io
import json
import os
import tarfile
from pathlib import Path

import numpy as np
import torch

from .attention import Memory
from .data import gather, prices
from .identity import ROOT, check, read
from .inference import check as integer_check
from .transport import encode

REF = read(ROOT / "configs/parents.json")


def fingerprint(net):
    h = hashlib.sha256()
    for name, v in net.state_dict().items():
        h.update(name.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def parent_file(seed):
    item = next(v for v in REF["full"] if v["name"] == f"relation-v4-{seed}.tar.gz")
    folder = Path(
        os.environ.get(
            "BABEL_PARENTS", "/root/autodl-tmp/babel-price-relation-gpu-v4/download"
        )
    )
    path = folder / item["name"]
    check(path, item)
    return path


def archive(path, seed, ref):
    members = {}
    with tarfile.open(path, "r:gz") as tar:
        for obj in tar:
            if not obj.isfile() or obj.name in members or obj.size > 256 * 2**20:
                raise ValueError("invalid member")
            members[obj.name] = tar.extractfile(obj).read()

    def info(k):
        return json.loads(members[k])

    manifest = info("manifest.json")
    assert set(members) == set(manifest) | {"manifest.json"}

    def verify(k, stamp):
        raw = members[k]
        assert (
            len(raw) == stamp["bytes"]
            and hashlib.sha256(raw).hexdigest() == stamp["sha256"]
        )

    for k, d in manifest.items():
        verify(k, d)
    token = ref["preflight_token"]
    assert hashlib.sha256(members["plan.json"]).hexdigest() == token
    assert (
        info("plan.json")["source"] == ref["code"]
        and not info("plan.json")["synthetic"]
    )
    assert (
        hashlib.sha256(members["experiment/release.json"]).hexdigest()
        == ref["code"]["release"]
    )
    spec = info("state/expected.json")
    latest = info("state/latest.json")
    assert spec["seed"] == seed and not spec["pilot"] and latest["token"] == token
    assert latest["step"] == 4096 and latest["file"] == "step-4096.pt"
    verify("state/step-4096.pt", latest)

    def load(name):
        return torch.load(
            io.BytesIO(members["state/" + name]), map_location="cpu", weights_only=True
        )

    state = load(latest["file"])
    v = state["trial"]
    assert (
        state["token"] == token
        and v["step"] == 4096
        and v["seed"] == seed
        and v["hashes"] == spec["hashes"]
    )
    assert set(v["models"]) == set("ABCD")
    with np.load(io.BytesIO(members["state/witness.npz"]), allow_pickle=False) as w:
        witness = {k: w[k] for k in ("A", "A_read", "A_example", "anchor", "ohlc")}
    return dict(
        seed=seed,
        model=v["models"]["A"],
        digest=spec["hashes"]["A"],
        initial=v["initial"],
        sample=load("replay.pt"),
        witness={k: torch.from_numpy(a.copy()) for k, a in witness.items()},
    )


METRICS = {
    "103": {
        "bytes": 227231,
        "sha256": "87228b5b157bc1718a7c4f2e8955627b1525d67293b9d794bb1b1a256f9a2bbf",
    },
    "104": {
        "bytes": 227303,
        "sha256": "f27463b2cf62f82cc6a30dd3f6804b109ef13f69cddec1060f8be4bd355e7174",
    },
}


def checked(seed):
    path = parent_file(seed)
    p = archive(path, seed, REF)
    # Bind legacy scores to their own unmodified report. Never count them as fresh evidence.
    with tarfile.open(path, "r:gz") as f:
        b = f.extractfile("state/metrics.json").read()
    assert hashlib.sha256(b).hexdigest() == METRICS[str(seed)]["sha256"]
    report = json.loads(b)
    assert report["seed"] == seed and report["token"] == REF["preflight_token"]
    assert report["initial"] == p["initial"]
    prior = report["arms"]["A"]
    p["prior_report_only"] = {k: prior[k] for k in ("estimate", "recall", "price")}
    print(f"Verified {path} seed {seed} step 4096 A={p['digest']}", flush=True)
    return p


@torch.no_grad()
def frozen(parent, device):
    torch.manual_seed(parent["seed"])
    zero = Memory()
    assert fingerprint(zero) == parent["initial"]
    net = Memory()
    net.load_state_dict(parent["model"], strict=True)
    for m in (zero, net):
        m.eval().requires_grad_(False).to(device)
    assert fingerprint(net) == parent["digest"]
    ins = parent["sample"]
    q = ins["q"][:2].to(device)
    ids = torch.arange(2, device=device)
    x = gather(q, ids, torch.ones_like(ids))
    w = parent["witness"]
    v = integer_check(net, x)
    assert np.array_equal(v, w["A"].numpy())
    assert torch.equal(net.read(net(x, True)).cpu(), w["A_read"])
    assert encode(v[0]) == w["A_example"].numpy().tobytes()
    anchor = (
        ins["anchor"][:2].reshape(-1).long()
        + q[:, :, 0, 0].flatten().cpu().long()
        + q[:, :, 1, 1].flatten().cpu().long()
    )
    assert torch.equal(anchor, w["anchor"]) and np.array_equal(
        prices(x.cpu().numpy(), anchor.numpy()), w["ohlc"].numpy()
    )
    return net, zero
