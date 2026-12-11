"""All market-dependent information reaching the equal-depth decoder passes through one state."""

import json
import math

import torch
from torch import nn
from torch.nn import functional as F

from .common import DESIGN, ROOT
from .prices import physical_fields


class Block(nn.Module):
    def __init__(self, width, heads, inner, state_width=None):
        super().__init__()
        self.heads = heads
        self.attention_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.ff_norm = nn.LayerNorm(width)
        self.gate_up = nn.Linear(width, 2 * inner, bias=False)
        self.down = nn.Linear(inner, width, bias=False)
        self.condition = nn.Linear(state_width, 2 * width) if state_width else None

    def forward(self, x, cos, sin, state=None):
        batch, length, width = x.shape
        h = self.attention_norm(x)
        if self.condition is not None:
            gain, bias = self.condition(state).chunk(2, dim=-1)
            h = h * (1 + gain[:, None, :].tanh()) + bias[:, None, :]
        q, k, v = (
            self.qkv(h)
            .reshape(batch, length, 3, self.heads, width // self.heads)
            .permute(2, 0, 3, 1, 4)
        )

        def rotate(x):
            e, o = x[..., ::2], x[..., 1::2]
            return torch.stack((e * cos - o * sin, e * sin + o * cos), dim=-1).flatten(
                -2
            )

        h = F.scaled_dot_product_attention(
            rotate(q), rotate(k), v, is_causal=self.condition is None
        )
        x = x + self.out(h.transpose(1, 2).reshape(batch, length, width))
        gate, value = self.gate_up(self.ff_norm(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(gate) * value)


class Rotary(nn.Module):
    def __init__(self, length, head_width):
        super().__init__()
        phase = torch.arange(length)[:, None] * torch.exp(
            -math.log(10000) * torch.arange(0, head_width, 2) / head_width
        )
        self.register_buffer("cos", phase.cos(), persistent=False)
        self.register_buffer("sin", phase.sin(), persistent=False)

    def forward(self, token):
        return self.cos[: token.size(1)].to(token.dtype), self.sin[: token.size(1)].to(
            token.dtype
        )


class Encoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        w, h = cfg["width"], cfg["heads"]
        self.price = nn.Sequential(
            nn.Linear(4, w // 4), nn.SiLU(), nn.Linear(w // 4, w // 4)
        )
        self.embed = nn.Linear(6 + w // 4, w)
        self.rotary = Rotary(cfg["window"], w // h)
        self.blocks = nn.ModuleList(
            Block(w, h, cfg["ff_width"]) for _ in range(cfg["layers"])
        )
        self.norm = nn.LayerNorm(w)
        self.final = nn.Linear(w, cfg["state"])

    def forward(self, x):
        token = self.embed(torch.cat((x, self.price(x[..., :4])), dim=-1))
        cos, sin = self.rotary(token)
        for block in self.blocks:
            token = block(token, cos, sin)
        with torch.autocast(device_type=token.device.type, enabled=False):
            return self.final(self.norm(token[:, -1].float()))


class Learner(nn.Module):
    def __init__(self, cfg=DESIGN, scales=None):
        super().__init__()
        w, s, t, k = (
            cfg["decoder_width"],
            cfg["state"],
            cfg["window"],
            cfg["address_channels"],
        )
        self.window, self.address_channels = t, k
        self.encoder = Encoder(cfg)
        self.expand = nn.Linear(s, t * k)
        self.in_proj = nn.Linear(k, w)
        self.address = nn.Parameter(torch.empty(t, w))
        nn.init.normal_(self.address, std=0.02)
        self.rotary = Rotary(t, w // cfg["decoder_heads"])
        self.decoder = nn.ModuleList(
            Block(w, cfg["decoder_heads"], cfg["decoder_ff"], s)
            for _ in range(cfg["decoder_layers"])
        )
        self.norm = nn.LayerNorm(w)
        self.output = nn.Linear(w, 4)
        if scales is None:
            scales = json.loads((ROOT / "configs/scales.json").read_text())[
                "scales_log_bp"
            ]
        self.register_buffer("scales", torch.as_tensor(scales, dtype=torch.float32))

    def decode(self, z):
        # Each slot has its own learned full-state projection. No historical token is forwarded.
        features = self.expand(z).reshape(len(z), self.window, self.address_channels)
        token = self.in_proj(features)
        token = token + self.address.to(token.dtype)
        cos, sin = self.rotary(token)
        for block in self.decoder:
            token = block(token, cos, sin, z)
        # bf16 can round away small moves on a large price level. Keep the physical readout in fp32.
        with torch.autocast(device_type=z.device.type, enabled=False):
            raw = self.output(self.norm(token.float()))
            return physical_fields(raw, self.scales)

    def forward(self, x):
        return self.decode(self.encoder(x))
