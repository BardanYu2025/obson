"""CPU synthetic only. n individual tokens and one shared summary token."""

import torch
from torch import nn
from torch.nn import functional as F


def rotation(x, phase):
    a, b = x[..., 0::2], x[..., 1::2]
    c, s = phase.cos(), phase.sin()
    return torch.stack([a * c - b * s, a * s + b * c], -1).flatten(-2)


def bias(p, valid, kind):
    # Two free heads, two price heads; same time RoPE in every variant.
    p = p[:, None, :]
    delta = p[..., None] - p[:, :, None, :]
    scaled = delta / p.new_tensor([1.5, 6.0])[None, :, None, None]
    if kind == "kernel":
        a = -0.5 * scaled.square()
    elif kind == "rotation":
        a = scaled.cos() - 1
    elif kind == "time":
        a = torch.zeros_like(scaled)
    else:
        raise ValueError(kind)
    ok = valid[:, None, :, None] & valid[:, None, None, :]
    a = torch.where(ok, a, 0.0)
    return torch.cat([torch.zeros_like(a), a], 1)


class Layer(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.ff = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)
        )

    def forward(self, x, t, b):
        batch, n, d = x.shape
        q, k, v = (
            self.qkv(self.norm(x))
            .view(batch, n, 3, 4, d // 4)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        a = F.scaled_dot_product_attention(
            rotation(q, t), rotation(k, t), v, attn_mask=b
        )
        x = x + self.out(a.transpose(1, 2).reshape(batch, n, d))
        return x + self.ff(x)
