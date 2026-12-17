"""Six joint losses, with one shared closed-window encoder."""

import torch
from torch import nn
from torch.nn import functional as F


def reflection(v):
    # Reflection about zero log price: change both signed fields and swap wicks.
    g, b, u, d = v.reshape(*v.shape[:-1], -1, 4).unbind(-1)
    return torch.stack((-g, -b, d, u), -1).reshape_as(v)


def split(z):
    r = reflection(z)
    return (z + r) / 2, (z - r) / 2


class Update(nn.Module):
    """A coupling subnetwork need not be invertible. No batch state or dropout."""

    def __init__(self, symmetry=False):
        super().__init__()
        self.symmetry = symmetry
        self.embed = nn.Sequential(nn.Linear(4, 32), nn.SiLU(), nn.Linear(32, 32))
        self.neighbors = nn.Linear(96, 32)
        self.qkv = nn.Linear(32, 96)
        self.out = nn.Sequential(nn.Linear(64, 48), nn.SiLU(), nn.Linear(48, 32))
        angle = torch.arange(32, dtype=torch.float64)[:, None] * 10000.0 ** (
            -torch.arange(0, 16, 2, dtype=torch.float64) / 16
        )
        self.register_buffer("cs", angle.cos())
        self.register_buffer("sn", angle.sin())

    def rotate(self, x):
        a, b = x[..., ::2], x[..., 1::2]
        return torch.stack(
            (a * self.cs - b * self.sn, a * self.sn + b * self.cs), -1
        ).flatten(-2)

    def forward(self, x):
        if not self.symmetry:
            return self.core(x)
        left, right = self.core(torch.cat((x, reflection(x)))).chunk(2)
        # Average over equivariant transforms of input and output. Then remove
        # time-independent bias in the update only, and bound each part's RMS.
        projected = (left + reflection(right)) * 0.5

        def balance(v):
            centered = v - v.mean(1, keepdim=True)
            return (
                centered / (0.01 + centered.square().mean((1, 2), keepdim=True)).sqrt()
            )

        even, odd = split(projected)
        if self.symmetry == "centered":
            # Even update only sees within-block fluctuations of signed fields.
            # Centering removes a common drift and the previous coupling's
            # broadcast translation, even at the second update.
            even = self.fluctuation(x)
            a = odd.reshape(-1, 32, 8, 4)
            xy = a[..., :2].mean(2, keepdim=True).expand(-1, -1, 8, -1)
            odd = torch.cat((xy, a[..., 2:]), -1).flatten(2)
        return balance(even) + balance(odd)

    def fluctuation(self, x):
        # Learn a bank of projections. No threshold, no supplied market label.
        p = x.reshape(-1, 32, 8, 4)[..., :2]
        centered = p - p.mean(2, keepdim=True)
        projected = F.linear(centered, self.embed[0].weight[:, :2])
        second = projected.square().mean(2).log1p()
        features = self.embed[2](second)
        return split(self.context(features))[0]

    def core(self, x):
        h = self.embed(x.reshape(-1, 32, 8, 4)).mean(2)
        return self.context(h)

    def context(self, h):
        edge = torch.zeros_like(h[:, :1])
        pad = torch.cat((edge, h, edge), 1)
        h = h + F.silu(self.neighbors(torch.cat([pad[:, :-2], h, pad[:, 2:]], -1)))
        q, k, v = self.qkv(h).reshape(-1, 32, 3, 2, 16).permute(2, 0, 3, 1, 4)
        attn = (self.rotate(q) @ self.rotate(k).transpose(-1, -2) / 4).softmax(-1)
        ctx = (attn @ v).transpose(1, 2).reshape(-1, 32, 32)
        return self.out(torch.cat([h, ctx], -1))


def unpack(v):
    return v.reshape(-1, 32, 8, 2, 4).transpose(2, 3).reshape(-1, 32, 2, 32).unbind(2)


def pack(a, b):
    return (
        torch.stack((a, b), 2).view(-1, 32, 2, 8, 4).transpose(2, 3).reshape(-1, 2048)
    )


class Memory(nn.Module):
    def __init__(self, symmetry=False):
        super().__init__()
        self.symmetry = symmetry
        self.f = Update(symmetry)
        self.g = Update(symmetry)
        self.double()

    def forward(self, x):
        if x.shape[1:] != (512, 4) or x.dtype != torch.float64:
            raise ValueError("expected [B,512,4] relative double")
        a, b = unpack(torch.asinh(x))
        u = a + self.f(b)
        v = b + self.g(u)
        return pack(u, v)

    def inverse(self, z):
        if z.shape[1:] != (2048,) or z.dtype != torch.float64:
            raise ValueError("keep the unnormalized 2048-D double vector")
        u, v = unpack(z)
        b = v - self.g(u)
        a = u - self.f(b)
        return pack(a, b).view(-1, 512, 4).sinh()


def unit(z):
    return F.normalize(z, dim=-1)


def make_views(x, choose, shared):
    # Each half sees four consecutive candles of each eight. Same choice for
    # every member of a batch, so the visibility pattern cannot give the ID.
    slot = torch.arange(8, device=x.device)[None, :] // 4

    def one(which):
        keep = (slot == which[:, None]).flatten()
        y = x.clone()
        y[:, ::4, 0] = 0.0  # even a kept four-bar group must not read a neighbor
        y = y.masked_fill(~keep[None, :, None], 0.0)
        return y, keep

    a, ma = one(choose)
    b, mb = one(torch.where(shared, choose, 1 - choose))
    return a, b, ma, mb


class Screen(nn.Module):
    def __init__(self, symmetry=False):
        super().__init__()
        self.symmetry = symmetry
        self.memory = Memory(symmetry)
        self.change = nn.Linear(64, 64, bias=False)
        self.fill = nn.Sequential(nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 64))
        self.double()

    def losses(self, previous, x, choose, shared, noise, *, also_state=False):
        # No target goes into memory, and task heads never feed retrieval.
        a, b, ma, mb = make_views(x, choose, shared)
        old, z, za, zb = self.memory(torch.cat([previous, x, a, b])).chunk(4)
        # Nontrivial price gradient: recover from a perturbed copy of z.
        # The exact clean inverse is separately verified after serialization.
        y = self.memory.inverse(z + 0.03 * noise.flatten(1))
        price = F.smooth_l1_loss(y.asinh(), x.asinh()) / 0.001
        change = self.change((z - old).reshape(-1, 32, 64)).reshape_as(x)
        delta = F.smooth_l1_loss(change, x.asinh() - previous.asinh())
        guess = self.fill(torch.cat([za, zb]).view(-1, 32, 64)).reshape(-1, 512, 4)
        left, right = guess.chunk(2)
        mask = (
            (
                F.smooth_l1_loss(left, x.asinh(), reduction="none")
                * (~ma)[None, :, None]
            ).mean()
            * 2
            + (
                F.smooth_l1_loss(right, x.asinh(), reduction="none")
                * (~mb)[None, :, None]
            ).mean()
            * 2
        ) / 2
        # Both masked states should agree with the untouched state.
        p, q, r = unit(za), unit(zb), unit(z)
        alignment = 1.0 - ((p + q) * r).sum(1).mean() / 2
        # Temporal negatives: the SAME partial observation read with the
        # wrong offset, a cyclic alignment test, not an artificial price seam.
        offsets = [0, 5, 11, 17, 23, 29]

        def shifts(u, v):
            scores = torch.stack([(u * v.roll(64 * k, 1)).sum(1) for k in offsets], 1)
            return -F.log_softmax(scores / 0.1, dim=1)[:, 0].mean()

        order = (shifts(p, q) + shifts(q, p)) / 2
        logits = p @ q.T / 0.1
        target = torch.arange(len(x), device=x.device)
        examples = (
            F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)
        ) / 2
        if self.symmetry:
            # Same two views, same negatives. Require a useful match even
            # when similarities are restricted to one transformation type.
            parts = []
            for i, j in zip(split(za), split(zb), strict=True):
                i, j = unit(i), unit(j)
                scores = i @ j.T / 0.1
                parts.append(
                    torch.stack(
                        [
                            (shifts(i, j) + shifts(j, i)) * 0.5,
                            (
                                F.cross_entropy(scores, target)
                                + F.cross_entropy(scores.T, target)
                            )
                            * 0.5,
                        ]
                    )
                )
            order, examples = (torch.stack([order, examples]) + sum(parts)) / 3
        terms = torch.stack([price, delta, mask, alignment, order, examples])
        return (terms, z) if also_state else terms
