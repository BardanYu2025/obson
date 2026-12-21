import hashlib
import json
from pathlib import Path
import torch
from .artificial import tape
from .grid import codes

CFG = json.loads(
    (Path(__file__).resolve().parents[1] / "configs/plan.json").read_text()
)


def digest(net):
    return hashlib.sha256(
        b"".join(p.detach().numpy().tobytes() for p in net.parameters())
    ).hexdigest()


def convert(q):
    v = q.copy()
    body = q[:, :, 1] - q[:, :, 0]
    v[:, :, 2] += body.clip(min=0)
    v[:, :, 3] += (-body).clip(min=0)
    return v


def make(x):
    r, b, u, down = x.double().unbind(-1)
    c = r.cumsum(1)
    o = c + b
    p = torch.stack(
        (o, torch.maximum(o, c) + u, torch.minimum(o, c) - down, c), -1
    ).numpy()
    return torch.from_numpy(convert(codes(p)[0])).float()


def clear(q, m):
    # Masked prices removed before any attention. Re-anchor the first visible bar.
    x = q * m[:, :, None]
    reset = m[:, 1:] & ~m[:, :-1]
    x[:, 1:, 0] -= x[:, 1:, 1] * reset
    x[:, 1:, 1] *= ~reset
    return x


def drop(q):
    y = q.roll(-1, 1)
    y[:, 0, 0] -= y[:, 0, 1]
    y[:, 0, 1] = 0
    y[:, -1] = 0
    return y


def batches(seed):
    n = CFG["batch"]
    for i in range(CFG["steps"]):
        g = torch.Generator().manual_seed(2100001 + i + seed * 10000)
        t = tape(n, seed * 10000 + i)[:, :513].clone()
        # Need independent rare large moves too. No technical patterns or extrema as labels.
        t[:, -1] *= torch.where(torch.rand(n, 1, generator=g) < 0.5, 1.0, 4.0)
        v = make(t)
        x = drop(v[:, :512])
        x[:, -1] = v[:, -1]
        # Earlier comparable prefixes. Same law, zero padding and explicit validity.
        lengths = torch.randint(2, 513, (n,), generator=g)
        m = torch.arange(512)[None, :] >= (512 - lengths[:, None])
        prefix = clear(x, m)
        w = (4, 8, 16, 32)[i % 4]
        cut = torch.randint(1, 512 // w - 1, (n,), generator=g)
        visible = (torch.arange(512)[None, :] // w) != cut[:, None]
        yield (x, prefix, m, visible)
