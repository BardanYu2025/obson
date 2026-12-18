"""Frozen synthetic prototype. Memory and examples do not share the full timeline."""

import torch
from torch import nn
from torch.nn import functional as F
from .geometry import Layer, bias


class Record(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Linear(4, 32)
        self.local = nn.Conv1d(32, 32, 5, padding=2)
        self.layer = Layer(32)
        self.register_buffer("w", 1e4 ** (-torch.arange(0, 8, 2).float() / 8))
        self.output = nn.Linear(32, 12)
        self.bar = nn.Linear(12, 4)
        self.delta = nn.Linear(12, 4, bias=False)

    def forward(self, x, price=True, show=None):
        # Four log OHLC coordinates, origin at the bar's own open.
        # The close log-price level is available only to relative distances.
        if show is None:
            show = torch.ones_like(x[:, :, 0], dtype=torch.bool)
        x = torch.where(show[:, :, None], x, 0.0)
        h = self.stem(x - x[:, :, :1])
        h = torch.where(show[:, :, None], h, 0.0)
        h = h + F.gelu(self.local(h.transpose(1, 2))).transpose(1, 2)
        a = bias(x[:, :, 3], show, "kernel" if price else "time")
        h = self.layer(h, torch.arange(x.shape[1])[:, None] * self.w, a)
        return self.output(h).half().float()


def codes(z, n):
    # The query length is not given at write time. No new network calls.
    pooled = z.reshape(*z.shape[:-2], n, -1, z.shape[-1]).mean(-2)
    centered = pooled - pooled.mean(-2, keepdim=True)
    return F.normalize(centered.flatten(-2), dim=-1)


def query(x):
    return x.reshape(-1, 64, 4)


def objective(m, arm, x, y, flip):
    # Paired observations, ordered addresses only in computing the loss.
    full = x[:, 1:]
    prev = x[:, :-1]
    active = arm != "time"
    z, old, hidden = m(
        torch.cat([full, prev, full]),
        active,
        torch.cat([torch.ones_like(flip), torch.ones_like(flip), flip]),
    ).chunk(3)
    # Independently encoded peer segments. No full-window positions.
    q = m(query(y[:, 1:]), active)
    tar = full - full[:, :, :1]
    price = F.smooth_l1_loss(m.bar(z), tar)
    delta = F.smooth_l1_loss(
        m.delta(z[:, -1] - old[:, -1]), tar[:, -1] - (prev[:, -1] - prev[:, -1, :1])
    )
    fill = F.smooth_l1_loss(m.bar(hidden)[~flip], tar[~flip])
    # Fixed 8-bar bins. train examples 64, transfer examples 96 with 12 bins.
    a = codes(z.reshape(-1, 64, 12), 8)
    b = codes(q, 8)
    sim = a @ b.T / 0.12
    lab = torch.arange(len(sim))
    match = (F.cross_entropy(sim, lab) + F.cross_entropy(sim.T, lab)) / 2
    return torch.stack([price, delta, fill, match])
