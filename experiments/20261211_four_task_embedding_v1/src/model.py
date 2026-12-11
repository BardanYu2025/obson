"""All market-dependent information reaching the equal-depth decoder passes through one state."""

import json
import math

import torch
from torch import nn
from torch.nn import functional as F

from .common import DESIGN, ROOT
from .prices import physical_fields


class Block(nn.Module):
    def __init__(self, width, heads, inner, state_width=None, layer_scale=0.1):
        super().__init__()
        self.heads = heads
        self.attention_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.ff_norm = nn.LayerNorm(width)
        self.gate_up = nn.Linear(width, 2 * inner, bias=False)
        self.down = nn.Linear(inner, width, bias=False)
        self.condition = nn.Linear(state_width, 2 * width) if state_width else None
        self.attention_scale = nn.Parameter(torch.full((width,), layer_scale))
        self.ff_scale = nn.Parameter(torch.full((width,), layer_scale))

    def forward(self, x, cos, sin, state=None):
        # FP32 residual stream; attention/FFN matmuls still use the enclosing BF16 autocast.
        x = x.float()
        batch, length, width = x.shape
        h = self.attention_norm(x)
        if self.condition is not None:
            gain, bias = self.condition(state).chunk(2, dim=-1)
            h = h * (1 + gain[:, None, :].tanh()) + bias[:, None, :].tanh()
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
        x = x + self.attention_scale * self.out(
            h.transpose(1, 2).reshape(batch, length, width)
        )
        gate, value = self.gate_up(self.ff_norm(x)).chunk(2, dim=-1)
        return x + self.ff_scale * self.down(F.silu(gate) * value)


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
        self.embed = nn.Linear(cfg["input_channels"] + w // 4, w)
        self.rotary = Rotary(cfg["window"], w // h)
        self.blocks = nn.ModuleList(
            Block(w, h, cfg["ff_width"], layer_scale=cfg["layerscale_initial"])
            for _ in range(cfg["layers"])
        )
        self.norm = nn.LayerNorm(w)
        self.final = nn.Linear(w, cfg["state"])
        self.state_norm = nn.LayerNorm(
            cfg["state"], eps=cfg["state_norm_eps"], elementwise_affine=False
        )

    def forward(self, x):
        token = self.embed(torch.cat((x, self.price(x[..., :4])), dim=-1))
        cos, sin = self.rotary(token)
        for block in self.blocks:
            token = block(token, cos, sin)
        with torch.autocast(device_type=token.device.type, enabled=False):
            return self.state_norm(self.final(self.norm(token[:, -1].float())))


class Learner(nn.Module):
    def __init__(self, cfg=DESIGN, scales=None, arm="local", loss_weights=None):
        super().__init__()
        if arm not in cfg["arms"]:
            raise ValueError("Unknown output parameterization")
        weights = cfg["loss_weights"] if loss_weights is None else loss_weights
        if (
            len(weights) != 4
            or not all(math.isfinite(v) for v in weights)
            or abs(sum(weights) - 1) > 1e-6
            or weights[0] < 0.5 - 1e-7
            or min(weights[1:]) < 0.05 - 1e-7
        ):
            raise ValueError(
                "All four tasks are mandatory; reconstruction >=0.5, auxiliaries >=0.05"
            )
        self.arm = arm
        self.cfg = cfg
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
            Block(
                w, cfg["decoder_heads"], cfg["decoder_ff"], s, cfg["layerscale_initial"]
            )
            for _ in range(cfg["decoder_layers"])
        )
        self.norm = nn.LayerNorm(w)
        self.output = nn.Linear(w, 4)
        nn.init.normal_(self.output.weight, std=0.001)
        nn.init.zeros_(self.output.bias)
        with torch.no_grad():
            self.output.bias[2:].fill_(-2.0)
        if scales is None:
            scales = json.loads((ROOT / "configs/scales.json").read_text())[
                "scales_log_bp"
            ]
        self.register_buffer("scales", torch.as_tensor(scales, dtype=torch.float32))
        self.delta_head = nn.Sequential(nn.Linear(s, 512), nn.SiLU(), nn.Linear(512, 8))
        self.similarity_head = nn.Sequential(
            nn.Linear(s, 512), nn.SiLU(), nn.Linear(512, cfg["similarity_width"])
        )
        nn.init.normal_(self.delta_head[-1].weight, std=0.001)
        nn.init.zeros_(self.delta_head[-1].bias)
        with torch.no_grad():
            self.delta_head[-1].bias.view(2, 4)[:, 1:3].fill_(-2.0)

        local = json.loads((ROOT / "configs/local-scales.json").read_text())
        self.register_buffer(
            "feature_scales", torch.tensor(local["feature_scales"], dtype=torch.float32)
        )
        self.register_buffer(
            "gap_scale", torch.tensor(local["gap_scale_log_bp"], dtype=torch.float32)
        )
        self.register_buffer(
            "period_feature_scales",
            torch.tensor(
                [local["by_period"][str(p)]["feature_scales"] for p in (1, 5, 15)],
                dtype=torch.float32,
            ),
        )
        self.register_buffer(
            "period_loss_scales",
            torch.tensor(
                [local["by_period"][str(p)]["scales_log_bp"] for p in (1, 5, 15)],
                dtype=torch.float32,
            ),
        )
        self.register_buffer(
            "loss_weights",
            torch.tensor(
                cfg["loss_weights"] if loss_weights is None else loss_weights,
                dtype=torch.float32,
            ),
        )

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
            return physical_fields(raw, self.scales, self.arm, self.gap_scale)

    def difference(self, delta):
        # Input is the full difference only; no absolute state or original bar bypass.
        with torch.autocast(device_type=delta.device.type, enabled=False):
            raw = self.delta_head(delta.float()).reshape(len(delta), 2, 4)
            shape = torch.stack(
                (
                    raw[..., 0],
                    F.softplus(raw[..., 1]),
                    F.softplus(raw[..., 2]),
                    raw[..., 3],
                ),
                dim=-1,
            )
            return shape * self.feature_scales

    def similarity(self, z):
        with torch.autocast(device_type=z.device.type, enabled=False):
            return self.similarity_head(z.float())

    def forward(self, x):
        return self.decode(self.encoder(x))
