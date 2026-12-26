import hashlib
import io
import json

import numpy as np
import torch
from torch import nn

from .identity import CFG
from .inference import decode, encode_batch
from .model import Model
from .verify import PARENTS

FOLDS = tuple(f"joint.fold.{i}" for i in range(6))


def fingerprint(obj):
    h = hashlib.sha256()

    def walk(value):
        if isinstance(value, torch.Tensor):
            t = value.detach().cpu().contiguous()
            h.update(str((tuple(t.shape), t.dtype)).encode())
            h.update(t.numpy().tobytes())
        elif isinstance(value, dict):
            for k, v in value.items():
                walk(k)
                walk(v)
        elif isinstance(value, (tuple, list)):
            for v in value:
                walk(v)
        else:
            h.update(repr(value).encode() + b"|")

    walk(obj.state_dict() if isinstance(obj, nn.Module) else obj)
    return h.hexdigest()


def load(b):
    return torch.load(io.BytesIO(b), map_location="cpu", weights_only=True)


@torch.no_grad()
def restore(arm, got, q, device):
    seed = int(arm[:3])
    torch.manual_seed(seed)
    zero = Model().to(device)
    if arm[-1] == "B":
        mats = load(got["start.pt"])
        assert set(mats) == set(FOLDS)
        for name in FOLDS:
            zero.get_parameter(name).copy_(mats[name])
    start = fingerprint(zero)
    if start != PARENTS["arms"][arm]["init"]:
        raise ValueError(
            f"{arm} initial weights differ from original CPU initialization. Use the original machine/environment."
        )
    net = Model().to(device)
    net.load_state_dict(load(got["public.pt"]), strict=True)
    for model in (net, zero):
        model.eval().requires_grad_(False)
        assert sum(p.numel() for p in model.parameters()) == 43361380
    p = load(got["proof.pt"])
    assert seed == p["seed"] and p["file"] == json.loads(got["latest.json"])["stamp"]
    assert fingerprint(net) == p["weights"] and np.array_equal(p["q"].numpy(), q)
    z = p["witness"]["record"].numpy()
    ref = p["witness"]["price"].numpy()
    # Decode bytes first. Then independently encode the original four train examples.
    recovered = decode(net, z)
    fresh = encode_batch(net, q)
    assert np.array_equal(z[:, :3], fresh[:, :3])
    rel = np.linalg.norm((fresh - z)[:, 3:], axis=1) / np.maximum(
        np.linalg.norm(z[:, 3:], axis=1), 1e-12
    )
    drift = max(
        float(np.abs(1e4 * np.log(a / ref)).max())
        for a in (
            recovered,
            decode(net, fresh),
            np.concatenate([decode(net, u[None]) for u in z]),
        )
    )
    if not (rel.max() <= CFG["fp32_relative"] and drift <= CFG["drift_bp"]):
        raise ValueError(f"Witness mismatch {rel.max()} / {drift}")
    print("Replay", arm, "content relative", rel.max(), "price bp", drift, flush=True)
    return (
        net,
        zero,
        dict(
            trained=p["weights"],
            initial=start,
            drift_bp=drift,
            relative=float(rel.max()),
        ),
    )


def unchanged(net, zero, rec):
    for model, key in [(net, "trained"), (zero, "initial")]:
        assert not model.training and all(
            not p.requires_grad and p.grad is None for p in model.parameters()
        )
        if fingerprint(model) != rec[key]:
            raise ValueError("parent mutation")
