"""A small learned interval encoder, without a feature bypass to the query."""

import torch
from torch import nn
from torch.nn import functional as F


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp = nn.Linear(48, 32)
        self.local = nn.Sequential(nn.Linear(64, 48), nn.SiLU(), nn.Linear(48, 32))
        self.squeeze = nn.ModuleDict({"64": nn.Linear(32, 24), "512": nn.Linear(32, 3)})
        self.mix = nn.Linear(192, 192)
        self.norm = nn.LayerNorm(192, elementwise_affine=False)

    def forward(self, x):
        h = self.inp(x.reshape(len(x), -1, 48))
        prev = F.pad(h[:, :-1], (0, 0, 1, 0))
        h = h + 0.3 * self.local(torch.cat([prev, h], dim=2))
        z = self.squeeze[str(x.size(1))](h).flatten(1)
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
