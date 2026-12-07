"""Frozen post-training price reader, one opening anchor per window."""

import torch
from torch import nn
from torch.nn import functional as F


class QuoteReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(768)
        self.state = nn.Sequential(nn.Linear(768, 96), nn.SiLU(), nn.Linear(96, 768))
        self.position = nn.Parameter(torch.randn(512, 768) * 0.12)
        self.out = nn.Sequential(nn.Linear(768, 96), nn.SiLU(), nn.Linear(96, 4))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, z):
        a = (z + self.state(self.norm(z)))[:, None, :]
        v = self.out(F.silu(a * (1 + self.position) + self.position))
        return torch.stack(
            (v[..., 0], F.softplus(v[..., 1]), F.softplus(v[..., 2]), v[..., 3]), -1
        )


def load_reader_states(path, checkpoint_digest):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("checkpoint_sha256") != checkpoint_digest:
        raise ValueError("Readers are not bound to this training checkpoint")
    return payload["states"]


def quotes(pred, anchor):
    """One external opening quote per window; no intermediate oracle closes."""
    body = pred[..., 0].double() * 1e-4
    ret = pred[..., 3].double() * 1e-4
    logc = torch.cumsum(torch.cat((body[:, :1], ret[:, 1:]), dim=1), dim=1)
    c = anchor.double()[:, None] * torch.exp(logc)
    o = c * torch.exp(-body)
    high = torch.maximum(o, c) + o * (pred[..., 1].double() * 1e-4)
    low = torch.maximum(
        torch.minimum(o, c) - o * (pred[..., 2].double() * 1e-4), o * 1e-10
    )
    return torch.stack((o, high, low, c), -1)
