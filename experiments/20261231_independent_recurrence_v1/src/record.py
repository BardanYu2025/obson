"""A bijection on all content coordinates. No sample-dependent side channel."""

import math
import torch
import torch.nn.functional as F
from torch import nn
from base import ROOT, sha, ensure, read
from network import Screen
from paths import raw
from model import CONTENT


def restore(folder, seed):
    meta = read(ROOT / "configs/parents.json")[str(seed)]
    path = folder / f"{seed}-warm.pt"
    ensure(sha(path) == meta["checkpoint"], "parent")
    weights, _ = torch.load(path, weights_only=True, map_location="cpu")
    for name in ("beta", "adjust"):
        ensure(torch.count_nonzero(weights.pop(name)) == 0, "unused controls")
    net = Screen()
    net.load_state_dict(weights, strict=True)
    net.requires_grad_(False)
    net.eval()
    return net


def repeat(n, seed):
    """Each family uses unrelated price sources across the nine charts."""
    g = torch.Generator().manual_seed(seed)

    def normal(*s):
        return torch.randn(*s, dtype=torch.double, generator=g)

    m = 9 * n
    route = torch.tensor([[0, 0, 1, 1], [0, 1, 0, 1], [0, 1, 1, 0]]).repeat(3 * n, 1)
    a = normal(m, 2, 8)
    part = a[torch.arange(m)[:, None], route]
    ret = (part + 0.5 * normal(m, 4, 8)) * torch.exp(0.3 * normal(m, 4, 1))
    # No resets at boundaries, and each observed block has its own wicks and noise.
    c = ret.flatten(1).cumsum(1)
    o = F.pad(c[:, :-1], (1, 0))
    q = torch.stack(
        (
            o,
            torch.maximum(o, c) + 0.35 * normal(m, 32).abs(),
            torch.minimum(o, c) - 0.35 * normal(m, 32).abs(),
            c,
        ),
        -1,
    )
    return raw(1e4 * torch.exp(q / 1e4))


def source(net, x, arm):
    if arm == "R":
        return F.pad(x.flatten(1), (0, CONTENT - 128))
    return torch.cat([net(t)[1] for t in x.split(128)]).detach()


class Change(nn.Module):
    def __init__(self, bank, linear=False):
        super().__init__()
        self.linear = linear
        d = bank.size(1)
        z = bank.double()
        mu = z.mean(0)
        e, u = torch.linalg.eigh((z - mu).T @ (z - mu) / len(z))
        sc = e.clamp_min(e.max() / 1024).sqrt()
        self.register_buffer("mu", mu)
        self.register_buffer("white", (u / sc) @ u.T)
        self.register_buffer("unwhite", (u * sc) @ u.T)
        self.register_buffer("eye", torch.eye(d, dtype=torch.double))
        self.skew = nn.Parameter(torch.zeros(2, d, d, dtype=torch.double))
        self.bend = nn.Parameter(torch.zeros(2, d, dtype=torch.double))
        self.gain = nn.Parameter(torch.zeros_like(self.bend))

    def maps(self):
        k = self.skew - self.skew.transpose(-1, -2)
        q = torch.linalg.solve(self.eye + k, self.eye - k)
        a = 0.8 * self.bend.tanh() * (0 if self.linear else 1)
        b = (math.log(2) * self.gain.tanh()).exp()
        return q, a, b

    def forward(self, z, m):
        q, a, b = m
        x = (z.double() - self.mu) @ self.white
        for i in range(2):
            x = x @ q[i]
            x = b[i] * (x + a[i] * x.abs())
        return x.float()

    def undo(self, z, m):
        q, a, b = m
        y = z.double()
        for i in (1, 0):
            y = (y / (b[i] * (1 + a[i] * y.sign()))) @ q[i].T
        return (self.mu + y @ self.unwhite).float()


def objective(v, seed, shuffle):
    # Same six queries and three candidates as the scoring rule. No class head.
    u = F.normalize(v.double(), dim=-1).view(-1, 3, 3, v.shape[-1])
    scores = u[:, 1:] @ u[:, :1].transpose(-2, -1)
    labels = torch.arange(3).expand(len(u), 2, 3)
    if shuffle:
        g = torch.Generator().manual_seed(seed)
        labels = torch.rand(len(u), 2, 3, generator=g).argsort(-1)
    return F.cross_entropy(16 * scores.flatten(0, 2), labels.flatten())
