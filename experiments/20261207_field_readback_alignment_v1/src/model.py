"""Causal encoder; its only public output is one vector per complete window."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .common import DESIGN


class Block(nn.Module):
    def __init__(self, width, heads, inner):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.norm2 = nn.LayerNorm(width)
        self.gate_up = nn.Linear(width, 2 * inner, bias=False)
        self.down = nn.Linear(inner, width, bias=False)

    def forward(self, x, cos, sin):
        n, t, w = x.shape
        q, k, v = (
            self.qkv(self.norm1(x))
            .reshape(n, t, 3, self.heads, w // self.heads)
            .permute(2, 0, 3, 1, 4)
        )

        def rotate(u):
            even, odd = u[..., ::2], u[..., 1::2]
            return torch.stack(
                (even * cos - odd * sin, even * sin + odd * cos), dim=-1
            ).flatten(-2)

        h = F.scaled_dot_product_attention(
            rotate(q), rotate(k), v, is_causal=True, dropout_p=0.0
        )
        x = x + self.out(h.transpose(1, 2).reshape(n, t, w))
        g, v = self.gate_up(self.norm2(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(g) * v)


class Encoder(nn.Module):
    def __init__(self, config=DESIGN):
        super().__init__()
        w = config["width"]
        self.price = nn.Sequential(
            nn.Linear(4, w // 4), nn.SiLU(), nn.Linear(w // 4, w // 4)
        )
        self.activity = nn.Sequential(
            nn.Linear(6, w // 4), nn.SiLU(), nn.Linear(w // 4, w // 4)
        )
        self.embed = nn.Linear(12 + 2 * (w // 4), w)
        self.blocks = nn.ModuleList(
            [
                Block(w, config["heads"], config["ff_width"])
                for _ in range(config["layers"])
            ]
        )
        self.final = nn.Linear(w, config["state"])
        hd = w // config["heads"]
        theta = torch.arange(512)[:, None] * torch.exp(
            -math.log(10000) * torch.arange(0, hd, 2) / hd
        )
        self.register_buffer("cos", theta.cos(), persistent=False)
        self.register_buffer("sin", theta.sin(), persistent=False)

    def forward(self, x):
        token = self.embed(
            torch.cat(
                (
                    x,
                    self.price(x[:, :, :4]),
                    self.activity(x[:, :, [4, 5, 6, 8, 9, 10]]),
                ),
                dim=-1,
            )
        )
        cos, sin = (
            self.cos[: x.size(1)].to(token.dtype),
            self.sin[: x.size(1)].to(token.dtype),
        )
        for layer in self.blocks:
            token = layer(token, cos, sin)
        # Adjacent 512-bar states overlap heavily. Round only the backbone, not its public output.
        with torch.autocast(device_type=token.device.type, enabled=False):
            return self.final(token[:, -1].float())


def scalar_key(value, width):
    # A fixed numeric dictionary shared by every date and position. It cannot collapse during fitting.
    scales = torch.exp(
        torch.linspace(math.log(0.25), math.log(64), width // 2, device=value.device)
    )
    angle = value.float().unsqueeze(-1) * scales
    return torch.cat((angle.sin(), angle.cos()), -1) / math.sqrt(width // 2)


class Learner(nn.Module):
    def __init__(self, config=DESIGN):
        super().__init__()
        z, w = config["state"], config["query_width"]
        self.encoder = Encoder(config)
        self.width = w
        self.context = nn.Linear(z, z, bias=False)
        self.address = nn.Parameter(torch.empty(512, z))
        nn.init.normal_(self.address, std=0.15)
        self.fields = nn.Linear(z, 6 * w, bias=False)
        self.delta = nn.Linear(z, 2 * w, bias=False)
        self.shape_key = nn.Linear(3 * w, w, bias=False)
        self.activity_key = nn.Linear(2 * w, w, bias=False)
        self.geometry = nn.Linear(z, 6)

    def queries(self, z, t):
        # Input and output rows are in chronological order, address 0 denotes the newest.
        addr = self.address[:t].flip(0)
        addressed = self.context(z)[:, None, :] * (1 + addr)
        q = self.fields(F.silu(addressed)).reshape(len(z), t, 6, self.width)
        return F.normalize(q.float(), dim=-1)
