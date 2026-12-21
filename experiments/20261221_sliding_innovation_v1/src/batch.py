from pathlib import Path
import hashlib
import json
import torch
from .artificial import tape, select
from .grid import codes

CFG = json.loads(
    (Path(__file__).resolve().parents[1] / "configs/plan.json").read_text()
)


def digest(net):
    return hashlib.sha256(
        b"".join(p.detach().numpy().tobytes() for p in net.parameters())
    ).hexdigest()


def make(x):
    r, b, u, lower = x.double().unbind(-1)
    c = r.cumsum(1)
    o = c + b
    p = torch.stack(
        [o, torch.maximum(o, c) + u, torch.minimum(o, c) - lower, c], -1
    ).numpy()
    return torch.from_numpy(codes(p)[0]).float()


def obscure(q, visible):
    # A visible bar after a hole starts at its own open. Its gap is not observable.
    out = q * visible[:, :, None]
    reset = visible[:, 1:] & (~visible[:, :-1])
    out[:, 1:, 0] -= reset * q[:, 1:, 1]
    out[:, 1:, 1] *= ~reset
    return out


def batches(seed):
    n = CFG["batch"]
    for i in range(CFG["steps"]):
        q = make(tape(n, seed * 10000 + i)[:, 1:513])
        w = CFG["widths"][i % 4]
        m = select(n, i + 145728, w)
        yield q, obscure(q, m), m, w
