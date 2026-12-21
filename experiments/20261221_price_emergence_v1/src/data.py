import hashlib
import json
from pathlib import Path
import torch
from .lattice import encode
from .artificial import tape, clean, select

CFG = json.loads(
    (Path(__file__).resolve().parents[1] / "configs/plan.json").read_text()
)


def digest(model):
    h = hashlib.sha256()
    for p in model.parameters():
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def prices(x):
    r, b, up, down = x.double().unbind(-1)
    c = r.cumsum(1)
    o = c + b
    return torch.stack(
        [o, torch.maximum(o, c) + up, torch.minimum(o, c) - down, c], -1
    ).numpy()


def code(x, m=None):
    return torch.from_numpy(encode(prices(x), None if m is None else m.numpy())).float()


def batches(seed):
    n = CFG["batch"]
    for start in range(0, CFG["steps"], 32):
        xs, ms = [], []
        for i in range(start, start + 32):
            xs.append(tape(n, seed * 10000 + i))
            ms.append(select(n, 320802 + i, CFG["widths"][i % 4]))
        v = torch.cat(xs)
        x, old = clean(v[:, 1:513]), clean(v[:, :512])
        m = torch.cat(ms)
        full = torch.ones_like(m)
        obs = torch.cat([full, full, m, ~m])
        q = code(torch.cat([x, old, x, x]), obs).reshape(4, 32, n, 512, 4)
        for i in range(32):
            g = slice(i * n, (i + 1) * n)
            yield (
                q[:, i].reshape(4 * n, 512, 4).contiguous(),
                x[g],
                old[g],
                m[g],
                CFG["widths"][i % 4],
            )
