"""Independent suffix encoders. No market fields can bypass the stored state."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .common import DESIGN
from .topics import SCALES


def rotary(x, positions):
    theta = positions.float()[:, None] * torch.exp(
        -math.log(10000) * torch.arange(0, 64, 2, device=x.device) / 64
    )
    a, b = x[..., ::2], x[..., 1::2]
    co, si = theta.cos().to(x.dtype), theta.sin().to(x.dtype)
    return torch.stack((a * co - b * si, b * co + a * si), -1).flatten(-2)


def elapsed(time, period):
    """Extra time between each pair. Only prior keys are used by the caller."""
    idx = torch.arange(time.size(1), device=time.device)
    excess = time.long() - time[:, :1].long() - period[:, None] * idx
    return (
        torch.log1p((excess[:, :, None] - excess[:, None, :]).clamp_min(0).float()) / 8
    )


class Attention(nn.Module):
    def __init__(self, d, source=None):
        super().__init__()
        self.q = nn.Linear(d, d, bias=False)
        self.kv = nn.Linear(source or d, 2 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.heads = d // 64

    def forward(self, x, context=None, pos=None, keypos=None, bias=None):
        def split(z):
            return z.unflatten(-1, (self.heads, 64)).transpose(1, 2)

        q = split(self.q(x))
        k, v = map(split, self.kv(x if context is None else context).chunk(2, -1))
        if pos is not None:
            q = rotary(q, pos)
        if keypos is not None:
            k = rotary(k, keypos)
        if bias is not None:
            bias = bias.to(dtype=q.dtype)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        return self.out(y.transpose(1, 2).flatten(-2)).float()


class FF(nn.Module):
    def __init__(self, d=256, inner=768):
        super().__init__()
        self.up = nn.Linear(d, inner * 2, bias=False)
        self.down = nn.Linear(inner, d, bias=False)

    def forward(self, x):
        g, v = self.up(x).chunk(2, -1)
        return self.down(F.silu(g) * v).float()


class Experts(nn.Module):
    """Capacity-free top two. Dispatch by position, never by score across a batch."""

    def __init__(self, base):
        super().__init__()
        self.common = FF(512, 1024)
        self.experts = nn.ModuleList(FF(512, 256) for _ in range(4))
        self.router = nn.Linear(512, 4, bias=False)
        self.register_buffer("priority", torch.zeros(4))
        self.register_buffer("loads", torch.zeros(4), persistent=False)
        self.observe = False
        self.trace = []
        with torch.no_grad():
            # The first 1024 channels are exactly the shared part of the dense FFN.
            for module, start, end in [
                (self.common, 0, 1024),
                (self.experts[0], 1024, 1280),
                (self.experts[1], 1280, 1536),
            ]:
                module.up.weight.copy_(
                    base.up.weight.view(2, 1536, 512)[:, start:end].reshape(-1, 512)
                )
                module.down.weight.copy_(base.down.weight[:, start:end])
            for module in self.experts:
                module.down.weight.mul_(
                    math.sqrt(256 / 1536)
                    if module is self.experts[2] or module is self.experts[3]
                    else 1
                )

    @torch.no_grad()
    def balance(self):
        # Only a completed update may affect the next one. No batch statistics at inference.
        target = self.loads.mean()
        error = (target - self.loads) / target.clamp_min(1)
        self.priority.add_(0.01 * error.clamp(-1, 1))
        self.priority.sub_(self.priority.mean()).clamp_(-2, 2)
        self.loads.zero_()

    def forward(self, x):
        rows = x.flatten(0, 1)
        with torch.autocast(device_type=x.device.type, enabled=False):
            logits = self.router(rows.float())
            choice = (logits + self.priority).topk(2, dim=1).indices
            score = logits.gather(1, choice)
            if self.training and torch.is_grad_enabled():
                self.loads.add_(
                    (choice.unsqueeze(-1) == torch.arange(4, device=x.device))
                    .float()
                    .sum((0, 1))
                )
            gates = score.softmax(1)
        if self.observe:
            self.trace.append(choice.detach().reshape(*x.shape[:2], 2))
        y = self.common(rows)
        for k, expert in enumerate(self.experts):
            i, j = torch.where(choice == k)
            # Distinct indices within one expert. Empty slices remain differentiable.
            values = expert(rows.index_select(0, i)) * gates[i, j, None]
            y = y.index_add(0, i, values)
        return y.reshape_as(x)


class Temporal(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = Attention(512)
        self.ff = FF(512, 1536)
        self.n1, self.n2 = nn.RMSNorm(512), nn.RMSNorm(512)
        self.time_gain = nn.Parameter(torch.zeros(4))

    def forward(self, x, pos, gap, future):
        # Heads 1-4 are ordinary RoPE. Heads 5-8 start without a gap preference.
        gain = F.pad(2 * self.time_gain.tanh(), (4, 0))
        bias = (gain[None, :, None, None] * gap[:, None]).masked_fill(
            future, float("-inf")
        )
        x = x + 0.1 * self.a(self.n1(x), pos=pos, keypos=pos, bias=bias)
        return x + 0.1 * self.ff(self.n2(x))


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(6, 256)
        self.embed = nn.Sequential(
            nn.Linear(6, 128),
            nn.SiLU(),
            nn.Linear(128, 256),
            nn.SiLU(),
            nn.Linear(256, 256),
        )
        self.convs = nn.ModuleList(
            nn.Conv1d(256, 256, 2, dilation=2**j) for j in range(6)
        )
        self.norms = nn.ModuleList(nn.RMSNorm(256) for _ in range(6))
        self.expand = nn.Linear(256, 512)
        self.blocks = nn.ModuleList(Temporal() for _ in range(12))
        self.fuse = nn.Sequential(nn.Linear(1280, 512), nn.RMSNorm(512))

    def forward(self, raw, time, period):
        x = self.linear(raw).float() + self.embed(raw).float()
        keep = [x]
        for j, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            inp = F.pad(norm(x).transpose(1, 2), (2**j, 0))
            x = x + F.silu(conv(inp).transpose(1, 2)).float()
            if j in [2, 5]:
                keep.append(x)
        x = self.expand(x).float()
        pos = torch.arange(1, x.size(1) + 1, device=x.device)
        gap = elapsed(time, period)
        future = pos[:, None] < pos[None, :]
        for block in self.blocks:
            x = block(x, pos, gap, future)
        return self.fuse(torch.cat(keep + [x], -1).float()).float()


class Reader(nn.Module):
    def __init__(self, source=256, mix=False):
        super().__init__()
        self.cross = Attention(256, source)
        self.mix = Attention(256) if mix else None
        self.n1, self.n2 = nn.RMSNorm(256), nn.RMSNorm(256)
        self.ff = FF()

    def forward(self, x, h, pos=None, keypos=None, bias=None):
        x = x + self.cross(self.n1(x), h, pos, keypos, bias)
        if self.mix is not None:
            x = x + self.mix(F.rms_norm(x, (256,)))
        return x + self.ff(self.n2(x))


def centers():
    # One-based bar coordinates: the mean of all centers is 256.5.
    return 0.5 + (torch.arange(28) + 0.5) * 512 / 28


def stored(z):
    # Use the serialized FP16 value on every path, even during training.
    return z.to(torch.float16).float()


def scale_view(row):
    return torch.cat(
        (F.normalize(row[..., :192].float(), dim=-1), row[..., 192:].float()), -1
    )


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = Backbone()
        self.slots = nn.Parameter(0.02 * torch.randn(32, 256))
        self.register_buffer("centers", centers())
        self.width = nn.Parameter(torch.full((3,), -math.log(2)))
        self.detail = nn.ModuleList(Reader(512, True) for _ in range(4))
        self.scopes = nn.ModuleList(Reader(512) for _ in range(4))
        self.out = nn.RMSNorm(256)
        self.scale_out = nn.RMSNorm(256)

    def enable_experts(self):
        for i in DESIGN["moe_layers"]:
            block = self.trunk.blocks[i - 1]
            block.ff = Experts(block.ff)

    def branch(self, x, time, per, n):
        if n not in SCALES or x.shape[1:] != (512, 6) or time.shape != x.shape[:2]:
            raise ValueError(
                "Use a complete native window and one of the four valid scales"
            )
        # Slice before any temporal computation. Drop the outside previous close.
        inp = x[:, -n:].clone()
        inp[:, 0, 3:] = 0
        h = self.trunk(inp, time[:, -n:], per)
        q = self.slots[28 + SCALES.index(n)].expand(len(x), 1, -1)
        pos = torch.arange(1, n + 1, device=x.device)
        for layer in self.scopes:
            q = layer(q, h, pos[-1:], pos)
        v = self.scale_out(q.float())
        return h, stored(
            torch.cat((F.normalize(v[..., :192], dim=-1), v[..., 192:].tanh()), -1)
        )

    def forward(self, x, time, period):
        if x.shape[1:] != (512, 6):
            raise ValueError("Expected 512 x 6")
        scales = []
        for n in SCALES:
            h, s = self.branch(x, time, period, n)
            scales.append(s)
        q = self.slots[:28].expand(len(x), -1, -1)
        pos = torch.arange(1, 513, device=x.device)
        sigma = 8 + 24 * self.width.sigmoid()
        bias = (
            -0.5
            * ((self.centers[:, None] - pos[None, :]) / sigma[:, None, None]).square()
        )
        bias = F.pad(bias, (0, 0, 0, 0, 0, 1))
        for layer in self.detail:
            q = layer(q, h, self.centers, pos, bias)
        return torch.cat([stored(self.out(q))] + scales, 1)


class Refine(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = Attention(256)
        self.norm, self.final = nn.RMSNorm(256), nn.RMSNorm(256)
        self.ff = FF()

    def forward(self, x, pos):
        x = x + self.a(self.norm(x), pos=pos, keypos=pos)
        return x + self.ff(self.final(x))


class PriceDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = nn.Parameter(0.02 * torch.randn(512, 256))
        self.read = Reader()
        self.refine = nn.ModuleList(Refine() for _ in range(4))
        self.out = nn.Sequential(nn.RMSNorm(256), nn.Linear(256, 5))
        self.register_buffer(
            "memory_pos", F.pad(centers(), (0, 4))
        )  # interval keys unrotated
        diff = torch.eye(512, dtype=torch.double)
        diff[1:, :-1] -= torch.eye(511, dtype=torch.double)
        self.register_buffer("diff", diff.float())
        self.register_buffer(
            "solve",
            torch.linalg.inv(
                torch.eye(512, dtype=torch.double)
                + DESIGN["lambda_path"] * (diff.T @ diff)
            ).float(),
        )

    def reconcile(self, level, change):
        with torch.autocast(device_type=level.device.type, enabled=False):
            return (
                level.float() + DESIGN["lambda_path"] * change.float() @ self.diff
            ) @ self.solve.T

    def forward(self, z):
        pos = torch.arange(1, 513, device=z.device)
        h = self.read(self.q.expand(len(z), -1, -1), z, pos, self.memory_pos)
        for layer in self.refine:
            h = layer(h, pos)
        level, r, g, u, lower = self.out(h).float().unbind(-1)
        level = level * 50
        r = r * 5
        gap = F.pad(g[:, 1:] * 3, (1, 0))
        x = self.reconcile(level, r)
        op = F.pad(x[:, :-1], (1, 0)) + gap
        return (
            torch.stack((x, x - op, F.softplus(u) * 3, F.softplus(lower) * 3), -1),
            level,
            r,
        )


class Questions(nn.Module):
    """Each interval question has four address fields. No interaction between questions."""

    def __init__(self):
        super().__init__()
        self.address = nn.ModuleList(nn.Embedding(513, 256) for _ in range(4))
        self.kind = nn.Embedding(3, 256)
        self.layers = nn.ModuleList(Reader() for _ in range(2))
        self.norm = nn.RMSNorm(256)
        self.values = nn.Linear(256, 10)
        self.loc = nn.Linear(256, 4 * 512)
        self.compare = nn.Linear(256, 2)

    def forward(self, z, addresses, types):
        q = self.kind(types)
        for i, embed in enumerate(self.address):
            q = q + embed(addresses[..., i])
        for layer in self.layers:
            q = layer(q, z)
        h = self.norm(q)
        return (
            self.values(h[:, :36]).float(),
            self.loc(h[:, :12]).float().unflatten(-1, (4, 512)),
            self.compare(h[:, 36:]).float(),
        )


class Network(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in DESIGN["arms"]:
            raise ValueError(arm)
        self.encoder = Encoder()
        self.decoder = PriceDecoder()
        self.shape = nn.Linear(192, 21)
        self.strength = nn.Linear(64, 2)
        self.questions = Questions()
        if arm == "moe":
            self.encoder.enable_experts()

    def routers(self):
        return [m for m in self.modules() if isinstance(m, Experts)]

    def direct(self, z):
        y = scale_view(z[:, -4:])
        return torch.cat(
            (self.shape(y[..., :192]), self.strength(y[..., 192:])), dim=-1
        ).float()
