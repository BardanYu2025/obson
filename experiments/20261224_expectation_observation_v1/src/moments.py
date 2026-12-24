"""A one-scalar view encoder, shared across both observations."""

import torch
from torch import nn
from .identity import CFG


def views(x):
    c = x[:, :, 3].reshape(len(x), 4, 128)
    return torch.stack([c[:, ::2], c[:, 1::2]], 1).reshape(len(x), 2, 256)


def normalize(x):
    # View-local, no cross-view price scale or anchor.
    return x / (x.square().mean(-1, keepdim=True) + 1e-6).sqrt()


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.time = nn.Parameter(0.1 * torch.randn(4, 256))
        self.content = nn.Parameter(0.1 * torch.randn(4, 1))
        self.out = nn.Sequential(
            nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 1), nn.Tanh()
        )

    def forward(self, c):
        u = normalize(c).unsqueeze(-2)
        weights = (self.time + self.content * u).softmax(-1)
        a = (u * weights).sum(-1) * 16
        return self.out(a).squeeze(-1)


def kernels(target):
    q = normalize(target)
    dot = q @ q.T
    sq = q.square() @ q.square().T
    n = q.size(1)
    return (dot + sq) / (2 * n), (dot.square() - sq) / (n * (n - 1))


def gain(code, gram):
    x = code - code.mean()
    return x @ (gram @ x) / (len(x) * (x @ x + len(x) * CFG["ridge"]))


def objective(code, c, joint):
    terms = []
    for j in (0, 1):
        one, two = kernels(c[:, 1 - j])
        a = gain(code[:, j], one)
        b = gain(code[:, j], two)
        terms.append(torch.stack([a, b]))
    g = torch.stack(terms).mean(0)
    return -g[0] - (g[1] if joint else g[1].detach()), g.detach()


def mechanical(c):
    # Only for the diagnostic comparison. One contrast per excursion.
    t = c.reshape(len(c), 2, 2, 128)
    return (t[:, :, :, :64].mean(-1) - t[:, :, :, 64:].mean(-1)).prod(-1).sign()


def centroid(c):
    # First temporal moment. Unlike a midpoint split, a translation of a
    # zero-area noiseless signal does not alter its moment.
    t = c.reshape(len(c), 2, 2, 128)
    time = torch.arange(128) - 63.5
    return (t * time).sum(-1).prod(-1).sign()
