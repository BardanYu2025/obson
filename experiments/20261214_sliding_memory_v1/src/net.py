"""A small learned interval encoder, without a feature bypass to the query."""

import torch
from torch import nn
from torch.nn import functional as F


def harmonics():
    # 3 banks x 64 orthonormal real functions. All nontrivial bins come in sin/cos pairs.
    t = torch.arange(512, dtype=torch.float64)
    f = torch.arange(1, 96, dtype=torch.float64)[:, None]
    theta = (2 * torch.pi / 512) * f * t[None]
    pair = torch.stack([theta.cos(), theta.sin()], 1).reshape(-1, 512) / 16.0
    ends = torch.stack([torch.ones_like(t), (-1.0) ** t]) / (512**0.5)
    return torch.cat([ends, pair], 0).reshape(3, 64, 512).float().contiguous()


def analyse(h, basis):
    # A matrix product for each of three learned scalar channels.
    return (
        torch.bmm(h.permute(2, 0, 1).contiguous(), basis.transpose(1, 2))
        .permute(1, 2, 0)
        .reshape(-1, 192)
    )


def synthesize(v, basis):
    return (
        torch.bmm(v.reshape(-1, 64, 3).permute(2, 0, 1).contiguous(), basis)
        .permute(1, 2, 0)
        .contiguous()
    )


def sliding_fields(x):
    # Left padding only, no wraparound. One flattened patch ending at each native bar.
    padded = F.pad(x, (0, 0, 7, 0))
    return torch.cat([padded[:, k : k + x.size(1)] for k in range(8)], dim=2)


def overlap_average(patches):
    # Position j is covered by windows ending at j..min(j+7,T-1).
    b, t, _ = patches.shape
    p = patches.reshape(b, t, 8, 3)
    summed = sum(F.pad(p[:, i:, 7 - i], (0, 0, 0, i)) for i in range(8))
    counts = torch.arange(t, 0, -1, device=p.device, dtype=p.dtype).clamp(max=8)
    return summed / counts[None, :, None]


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.rolling = False
        self.register_buffer("basis", harmonics(), persistent=False)
        self.inp = nn.Linear(48, 32)
        self.local = nn.Sequential(nn.Linear(64, 48), nn.SiLU(), nn.Linear(48, 32))
        self.squeeze = nn.ModuleDict({"64": nn.Linear(32, 24), "512": nn.Linear(32, 3)})
        self.mix = nn.Linear(192, 192)
        self.norm = nn.LayerNorm(192, elementwise_affine=False)

    def forward(self, x):
        sliding = self.rolling and x.size(1) == 512
        if sliding and not torch.is_grad_enabled() and len(x) > 64:
            return torch.cat([self.forward(a) for a in x.split(64)])
        h = self.inp(sliding_fields(x) if sliding else x.reshape(len(x), -1, 48))
        offset = 8 if sliding else 1
        prev = F.pad(h[:, :-offset], (0, 0, offset, 0))
        h = h + 0.3 * self.local(torch.cat([prev, h], dim=2))
        v = self.squeeze[str(x.size(1))](h)
        z = analyse(v, self.basis) if sliding else v.flatten(1)
        return self.norm(z + 0.10 * self.mix(z))


class IntervalNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = Encoder()
        self.route = nn.Linear(192, 192)
        self.expand = nn.Linear(3, 24)
        self.read = nn.Linear(24, 24)
        self.position = nn.Linear(192, 2)
        self.motion = nn.ModuleDict(
            {str(t): nn.Linear(192, 2 * t - 1) for t in [64, 512]}
        )
        self.ohlc = nn.ModuleDict({str(t): nn.Linear(192, 4 * t) for t in [64, 512]})

    def query(self, z, index):
        # Lift only the stored vector. No handle to encoder tokens or child prices.
        v = z + 0.1 * self.route(z)
        if self.enc.rolling and not torch.is_grad_enabled() and len(z) > 64:
            parts = [
                self.query(a, b)
                for a, b in zip(z.split(64), index.split(64), strict=True)
            ]
            return tuple(torch.cat(values) for values in zip(*parts, strict=True))
        if self.enc.rolling:
            # Re-expand only the 192 coordinates, restoring the typical per-channel RMS.
            decoded = synthesize(v, self.enc.basis) * 8**0.5
            fields = overlap_average(self.expand(decoded))
        else:
            fields = self.expand(v.reshape(-1, 64, 3)).reshape(-1, 512, 3)
        pos = index[:, None] + torch.arange(64, device=z.device)
        part = fields[torch.arange(len(z), device=z.device)[:, None], pos]
        q = self.read(part.reshape(-1, 8, 24)).flatten(1)
        return F.layer_norm(q, (192,)), self.position(q)


def spread(x):
    # Avoid falsely treating adjacent parents as independent.
    return F.relu(0.65 - (x.var(0, unbiased=False) + 1e-4).sqrt()).mean()


def motion_loss(net, z, p):
    # Prefix sums turn all pointwise outputs into signed/travel predictions at any lag.
    c = p[:, :, 3]
    t = c.shape[1]
    y = net.motion[str(t)](z)
    d = c[:, 1:] - c[:, :-1]
    change = y[:, 1:].reshape(len(y), t - 1, 2)
    target = torch.stack((d, d.abs()), 2)
    errors = change - target
    one = errors.square().mean((0, 1))
    sums = F.pad(errors.cumsum(1), (0, 0, 1, 0))
    # equal contribution per lag after dividing by length in squared units
    spans = [1 << i for i in range(1, (t - 1).bit_length())] + [t - 1]
    multi = torch.stack(
        [(sums[:, k:] - sums[:, :-k]).square().mean((0, 1)) / k for k in spans]
    ).mean(0)
    e = 0.5 * one + 0.5 * multi
    return torch.stack((e[0] + 0.1 * F.mse_loss(y[:, 0], c[:, 0]), e[1]))


def objective(net, teacher, packed, motion, replay):
    p, s, idx, place = packed
    z, child = net.enc(p), net.enc(s)
    q, coords = net.query(z, idx)
    with torch.no_grad():
        target = teacher(s)
    both = s.repeat(2, 1, 1)
    ans = {
        "align": F.mse_loss(q, target.repeat(2, 1)),
        "position": F.mse_loss(coords, place),
        "spread": (spread(z[: len(s)]) + spread(child) + spread(q[: len(s)])) / 3,
    }
    if motion:
        mv = (
            motion_loss(net, z, p)
            + motion_loss(net, child, s)
            + motion_loss(net, q, both)
        ) / 3
        ans.update(net=mv[0], travel=mv[1])
    if replay:
        # Only the two original independently encoded rows can see the price decoder.
        ans["price"] = (
            F.mse_loss(net.ohlc["512"](z), p[:, :, :4].flatten(1))
            + F.mse_loss(net.ohlc["64"](child), s[:, :, :4].flatten(1))
        ) / 2
    return ans


@torch.no_grad()
def update_teacher(teacher, enc, rate):
    for t, p in zip(teacher.parameters(), enc.parameters(), strict=True):
        t.lerp_(p, 1 - rate)
