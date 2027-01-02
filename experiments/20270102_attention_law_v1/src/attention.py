"""Shared attention, generated markets only. No access to tapes or real weights."""

import torch
from torch import nn
import numpy as np
import hashlib
from base import ensure

ARMS = ("positive", "linear", "signed")
SEEDS = (873, 874)
STEPS = 768
BATCH = 32
LEN = 128
WIDTH = 8
M = 4096


def reverse():
    i = np.arange(16)
    # Negate gap and body, exchange upper and lower.
    return ((i ^ 12) & 12) | ((i & 1) << 1) | ((i & 2) >> 1)


def partners(world):
    if world == "mirror":
        return reverse()
    if world == "hidden":
        x = np.random.default_rng(3024).permutation(16)
        a = np.empty_like(x)
        a[x] = x.reshape(8, 2)[:, ::-1].ravel()
        return a
    raise ValueError(world)


def generate(rng, n, t, world):
    # Observable shape bits. At step i only x[i-1] and COMPLETED transitions are visible.
    context = rng.integers(0, 8, (n, t))
    shape = (context >> 2) * 8 + (context & 3)
    u = rng.random((n, t))
    x = shape.copy()
    x[:, 0] += 4 * (u[:, 0] < 0.5)
    if world == "null":
        x[:, 1:] += 4 * (u[:, 1:] < 0.5)
        return x
    raw = rng.random((n, 16))
    if world != "independent":
        j = partners(world)
        flip = j < np.arange(16)
        raw[:, flip] = 1 - raw[:, j[flip]]
    row = np.arange(n)
    for i in range(1, t):
        x[:, i] += 4 * (u[:, i] < raw[row, x[:, i - 1]])
    return x


def oracle(world):
    w = np.zeros((16, 16, 2))
    if world != "fair":
        w[:, :, 0] = np.eye(16)
    if world not in ("fair", "independent"):
        w[np.arange(16), partners(world), 1] = 1
    return (w * M).astype("<i4")


def state(x):
    # N,T-1,16,2, zero counts at first query. No future symbols in the prefix.
    y = (x[:, 1:] >> 2) & 1
    a = 2 * x[:, :-1] + y
    run = torch.zeros((*a.shape, 32)).scatter_(-1, a.unsqueeze(-1), 1.0).cumsum(1)
    n = torch.cat((torch.zeros_like(run[:, :1]), run[:, :-1]), 1)
    return x[:, :-1], y.float(), n.reshape(*a.shape, 16, 2)


class Attention(nn.Module):
    def __init__(self, arm):
        super().__init__()
        ensure(arm in ARMS, "arm")
        self.arm = arm
        self.up = nn.Linear(4, 32)
        self.down = nn.Linear(32, WIDTH)
        self.skip = nn.Parameter(torch.tensor(2.5))
        v = torch.arange(16)[:, None]
        self.register_buffer(
            "patterns", 2 * ((v >> torch.arange(3, -1, -1)) & 1).float() - 1
        )

    def table(self):
        f = self.up(self.patterns)
        if self.arm != "linear":
            f = torch.nn.functional.silu(f)
        f = self.down(f)
        s = (f @ f.T) / (WIDTH**0.5)
        negative = -s if self.arm != "positive" else torch.full_like(s, -torch.inf)
        w = torch.stack((s, negative, self.skip.expand_as(s)), -1).softmax(-1)
        return w[:, :, :2]

    def forward(self, k, n):
        w = self.table()[k]
        success = (w[..., 0] * n[..., 1] + w[..., 1] * n[..., 0]).sum(-1)
        total = ((w[..., 0] + w[..., 1]) * (n[..., 0] + n[..., 1])).sum(-1)
        return (1 + success) / (2 + total)

    def compact(self):
        with torch.no_grad():
            return np.rint(self.table().numpy() * M).astype("<i4")


def digest_model(net):
    h = hashlib.sha256()
    for v in net.parameters():
        h.update(v.detach().numpy().tobytes())
    return h.hexdigest()


def loss(p, y):
    return -(y * p.log2() + (1 - y) * torch.log2(1 - p)).mean()


def train(seed, world):
    models = {}
    opts = {}
    for arm in ARMS:
        torch.manual_seed(seed)
        net = models[arm] = Attention(arm)
        opts[arm] = torch.optim.AdamW(
            net.parameters(), lr=0.01, weight_decay=0.001, foreach=False
        )
    ensure(len({digest_model(v) for v in models.values()}) == 1, "starts")
    audit = dict(
        init=digest_model(net),
        parameters=sum(p.numel() for p in net.parameters()),
        progress=[],
    )
    rng = np.random.default_rng(seed + 300)
    check = state(
        torch.from_numpy(generate(np.random.default_rng(seed + 3000), 128, LEN, world))
    )
    ks, ys, ns = check
    h = hashlib.sha256()
    for i in range(STEPS + 1):
        if i in (0, 32, 128, 384, STEPS):
            with torch.no_grad():
                rec = {a: float(loss(net(ks, ns), ys)) for a, net in models.items()}
            audit["progress"].append(dict(step=i, bits=rec))
            print(world, seed, i, {k: round(v, 5) for k, v in rec.items()}, flush=True)
        if i == STEPS:
            break
        x = generate(rng, BATCH, LEN, world)
        h.update(x.tobytes())
        k, y, n = state(torch.from_numpy(x))
        for arm, net in models.items():
            opt = opts[arm]
            opt.zero_grad(set_to_none=True)
            v = loss(net(k, n), y)
            ensure(torch.isfinite(v).item(), "loss")
            v.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
    audit["exposure"] = h.hexdigest()
    return models, audit
