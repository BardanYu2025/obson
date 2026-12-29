"""Pure synthetic experiment. Prices here are generated in log basis points."""

import math
import hashlib
import torch
from torch import nn
from model import Model, CONTENT, N, relative
from checks import ensure

SEEDS = (1811, 1812)
STEPS = 3072
BATCH = 32
LIMIT = 0.25
K = 4
SPANS = (16, 32)
PROBE = 24


def walk(size, seed):
    g = torch.Generator().manual_seed(seed)

    def r(low, high):
        return torch.randint(low, high + 1, (size, N), generator=g)

    drift = torch.randint(-1, 2, (size, 8), generator=g).repeat_interleave(4, 1)
    body = r(-2, 2) + drift
    gap = r(-2, 2) * (r(0, 7) == 0)
    gap[:, 0] = 0
    c = (gap + body).cumsum(1)
    o = c - body
    h = torch.maximum(o, c) + r(0, 4)
    low = torch.minimum(o, c) - r(0, 4)
    return torch.stack([o, h, low, c], -1).float()


def inputs(rows):
    quote = 100 * torch.exp(rows.double() / 1e4)
    return relative(quote, torch.full((len(rows),), N))


def pieces(rows, n):
    x = rows[:, -n:].reshape(len(rows), 2 * K, -1, 4)
    ticks = x.flatten(2)
    d = (ticks[:, :K, None, :, None] - ticks[:, None, K:, None, :]).abs().mean((-1, -2))
    v = d - d.mean(-1, keepdim=True)
    m = v - v.mean(-2, keepdim=True)
    y = x.mean(-1)
    h = y - y.mean(-1, keepdim=True)
    t = h[:, :K] @ h[:, K:].transpose(1, 2) / h.size(2)
    return torch.stack([d - m, m, t], 1)


def target(x):
    return torch.stack([pieces(x, n) for n in SPANS], 1)


def label(x):
    # Never used for the encoder, scale calibration or supervised head.
    c = x[:, -PROBE:].reshape(len(x), 2 * K, -1, 4)
    a = c[:, :K, :, 1].amax(-1).unsqueeze(-1)
    low = c[:, K:, :, 2].amin(-1).unsqueeze(1)
    h = c[:, K:, :, 1].amax(-1).unsqueeze(1)
    return ((a > low) & (a < h)).float() - ((a < low) | (a > h)).float()


def mirrors(x):
    pivot = x[:, N // 2 - 1 : N // 2, 3:4]

    def flip(v):
        return 2 * pivot - v[:, :, [0, 2, 1, 3]]

    a, b = x.chunk(2, 1)
    return torch.stack(
        [torch.cat([u, v], 1) for u in (a, flip(a)) for v in (b, flip(b))], 1
    )


def interaction(x):
    return (x[:, 0] - x[:, 1] - x[:, 2] + x[:, 3]) / 4


def digest(m):
    d = hashlib.sha256()
    for k, v in m.state_dict().items():
        d.update(k.encode())
        d.update(v.contiguous().numpy().tobytes())
    return d.hexdigest()


def build(seed):
    torch.manual_seed(seed)
    net = Model()
    read = nn.Linear(CONTENT, len(SPANS) * 3 * K * K)
    nn.init.zeros_(read.bias)
    # Both groups must start with non-zero linear weights so the joint signal is live.
    nn.init.normal_(read.weight, std=0.01)
    return net, read


def mae(pred, x):
    e = pred - x
    return (e.abs().sum() + (e[..., 1:] - e[..., :1]).abs().sum()) / (
        (N * 7 - 1) * len(x)
    )


def vector(xs):
    return torch.cat([x.detach().reshape(-1) for x in xs])


def project(p, q, base):
    """Apply a Euclidean correction to the actual AdamW displacement. No optimizer state shared."""
    p, q, base = p.double(), q.double(), base.double()
    r = q - p * ((q @ p) / (p @ p).clamp_min(1e-60))
    extra = -LIMIT * base.norm() * r / q.norm().clamp_min(1e-30)
    return torch.where((p.norm() > 0) & (q.norm() > 0), extra, torch.zeros_like(extra))


def rate(t):
    return 0.0015 * (
        t / 128
        if t <= 128
        else 0.05 + 0.95 * (1 + math.cos(math.pi * (t - 128) / (STEPS - 128))) / 2
    )


def optim(net, reader):
    a, b = net.groups()
    ensure(
        len(a + b) == len(list(net.parameters())) == len(set(map(id, a + b))),
        "parameter partition",
    )
    return torch.optim.AdamW(a + b, lr=rate(1), foreach=False), torch.optim.AdamW(
        reader.parameters(), lr=rate(1), foreach=False
    )


@torch.no_grad()
def look(net, head, x, truth):
    valid = torch.ones(x.shape[:2], dtype=torch.bool)
    mats = net.joint.matrices()
    z = net.joint.pack(net.hidden(x, valid), mats)
    y = net.decode(z, mats, valid)
    return [
        float(mae(y, x)),
        float((head(z).reshape_as(truth) - truth).square().mean()),
    ]


def step(net, head, pair, x, truth, t, send, audit=None):
    po, ro = pair
    for op in pair:
        op.param_groups[0]["lr"] = rate(t)
        op.zero_grad(set_to_none=True)
    a, b = net.groups()
    valid = torch.ones(x.shape[:2], dtype=torch.bool)
    mat = net.joint.matrices()
    z = net.joint.pack(net.hidden(x, valid), mat)
    decoded = net.decode(z, mat, valid)
    price = mae(decoded, x)
    score = head(z).reshape_as(truth)
    relation = (score - truth).square().mean()
    aux = torch.autograd.grad(relation, a + list(head.parameters()), retain_graph=True)
    q = vector(aux[: len(a)])
    for par, g in zip(head.parameters(), aux[len(a) :], strict=True):
        par.grad = g
    price.backward()
    p = vector([f.grad for f in a])
    for group in (a, b, list(head.parameters())):
        nn.utils.clip_grad_norm_(group, 1.0, error_if_nonfinite=True, foreach=False)
    pre = vector(a)
    po.step()
    ro.step()
    base = vector(a) - pre
    delta = project(p, q, base).float()
    trial = audit is not None and (t == 1 or t % 32 == 0)
    if trial:
        alone = look(net, head, x, truth)
    with torch.no_grad():
        if send:
            nn.utils.vector_to_parameters(vector(a) + delta, a)
    if trial:
        audit.append(dict(step=t, base=alone, applied=look(net, head, x, truth)))
    real = vector(a) - pre - base
    if not send:
        ensure(not real.any(), "base changed")
    scale = base.norm().clamp_min(1e-10)
    metrics = torch.stack(
        [
            price.detach(),
            relation.detach(),
            real.norm() / scale,
            (real @ p) / (scale * p.norm()).clamp_min(1e-20),
            (real @ q) / (scale * q.norm()).clamp_min(1e-20),
            (p @ q) / (p.norm() * q.norm()).clamp_min(1e-20),
            ((base + real) @ p) / (scale * p.norm()).clamp_min(1e-20),
            base.norm(),
            p.norm(),
            q.norm(),
        ]
    )
    ensure(bool(torch.isfinite(metrics).all()), "non-finite step")
    return metrics


def serialize(c):
    a = c.detach().contiguous()
    b = torch.frombuffer(bytearray(a.numpy().tobytes()), dtype=torch.float32)
    return b.view_as(a)
