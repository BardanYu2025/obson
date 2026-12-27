"""A stored vector is the only per-example input to the primary reader."""

import numpy as np
import torch
from .model import Joint, relative
from .inference import (
    array,
    device,
    matrices,
    state_bytes,
    validate,
    decode,
    encode_batch,
)
from .identity import CFG

LEARNED = ("initial", "before", "unpack", "layer3", "layer6")
READS = (*LEARNED, "decoded", "wrong")


@torch.no_grad()
def expand(c, mats):
    if c.ndim != 2 or c.shape[1] != 4093 or c.dtype != torch.float32:
        raise ValueError("Expected 4093 FP32 learned coordinates")
    return Joint.unpack(c, mats)


def content(z, dev):
    # Copy only the learning payload. The three metadata positions are inaccessible.
    return torch.from_numpy(z[:, 3:].copy()).to(dev)


@torch.no_grad()
def features(net, zero, q):
    dev = device(net)
    x, mask, anchor, s = relative(
        torch.as_tensor(np.ascontiguousarray(q), device=dev, dtype=torch.float64),
        torch.full((len(q),), 512, device=dev, dtype=torch.long),
    )
    mats = matrices(net)
    h = net.hidden(x, mask)
    z = state_bytes(
        torch.cat(
            [
                s.new_full((len(q), 1), 512),
                anchor[:, None],
                s[:, None],
                net.joint.pack(h, mats),
            ],
            dim=1,
        )
    )
    validate(z)
    # Fresh byte copies; each path is independent of the other paths.
    fresh = encode_batch(zero, q)
    views = {
        "initial": expand(content(fresh, dev), matrices(zero)),
        "before": h,
        "unpack": expand(content(z, dev), mats),
    }

    def observer(key):
        def watch(_module, _args, out):
            if key in views:
                raise RuntimeError("repeated reader hook")
            views[key] = out

        return watch

    hooks = []
    try:
        for i in (3, 6):
            hooks.append(net.reader[i - 1].register_forward_hook(observer(f"layer{i}")))
        p = decode(net, z)
    finally:
        for hook in hooks:
            hook.remove()
    assert set(views) == set(LEARNED)
    return views, p, z, fresh


@torch.no_grad()
def apply(views, w, p):
    s = {k: array(views[k].double() @ w[k]) for k in LEARNED}
    s["decoded"] = p[..., 1:3]
    s["wrong"] = np.roll(s["unpack"], 256, axis=1)
    for v in s.values():
        if v.shape != (len(p), 512, 2) or not np.isfinite(v).all():
            raise ValueError("scores")
    return s


@torch.no_grad()
def audit(z, mats, w):
    # The transpose maps scores directly back to content directions without
    # any price reader. Check real FP32 evaluation and the double-precision identity.
    ids = [0, 75, 127, 128, 383, 384, 463, 511]
    c = content(z, w.device)
    w = w.double()
    if not torch.isfinite(w).all() or (w.norm(dim=0) == 0).any():
        raise ValueError("invalid comparison direction")
    normal = (c.double().norm(dim=1)[:, None, None] * w.norm(dim=0)).clamp_min(1e-20)
    real = expand(c, mats)[:, ids].double() @ w
    q, b, v = mats
    m64 = (q.double(), [r.double() for r in b], [r.double() for r in v])
    sparse = w.new_zeros((2 * len(ids), 512, 512))
    for j, i in enumerate(ids):
        sparse[2 * j : 2 * j + 2, i] = w.T
    direct = (c.double() @ Joint.pack(sparse, m64).T).reshape(len(z), len(ids), 2)
    expanded = Joint.unpack(c.double(), m64)[:, ids] @ w
    errors = {
        k: float(((a - direct).abs() / normal).max())
        for k, a in (("double", expanded), ("float", real))
    }
    for k, x in errors.items():
        if not x <= CFG["adjoint_" + k]:
            raise ArithmeticError(f"adjoint {errors}")
    return errors
