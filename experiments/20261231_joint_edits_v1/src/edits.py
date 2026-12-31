"""Joint changes in one content vector. No edit labels enter the encoder."""

from itertools import combinations, product

import torch
import torch.nn.functional as F

PAIRS = torch.tensor(list(combinations(range(4), 2)))
SIGNS = torch.tensor(list(product([-1, 1], repeat=4)))
CLASSES = torch.tensor([[1, 1, -1, -1], [1, -1, 1, -1], [1, -1, -1, 1]])
EYE = torch.eye(6)


def pairs(v):
    return v[..., PAIRS].prod(-1)


W = pairs(SIGNS)


def reverse(q):
    return q.flip(-2)[..., [3, 1, 2, 0]]


def order(q):
    return (q[..., 1].argmax(-1) < q[..., 2].argmin(-1)).long() * 2 - 1


def level(q):
    # Logarithmic average of the bar midpoints, first half versus second.
    mid = q[..., [1, 2]].log().mean(-1)
    return (mid[..., :4].mean(-1) > mid[..., 4:].mean(-1)).long() * 2 - 1


def sources(n, seed):
    g = torch.Generator().manual_seed(seed)
    have = 0
    kept = []
    while have < n:
        m = n - have + 4

        def norm(k):
            return torch.randn(m, 4, k, generator=g, dtype=torch.float64)

        u = norm(8)
        c = (u - u.mean(-1, keepdim=True)).cumsum(-1)
        c[..., -1] = 0
        o = F.pad(c[..., :-1], (1, 0))
        s = (norm(1).clamp(-2, 2) * 0.55).exp()
        raw = torch.stack(
            (
                o,
                torch.maximum(o, c) + 0.15 * norm(8).abs(),
                torch.minimum(o, c) - 0.15 * norm(8).abs(),
                c,
            ),
            -1,
        )
        q = 1000 * (s[..., None] * raw / 10000).exp()
        keep = (q[..., 1].argmax(-1) != q[..., 2].argmin(-1)).all(-1)
        kept.append(q[keep])
        have += len(kept[-1])
    return torch.cat(kept)[:n]


def orbit(raw):
    return (
        torch.where(
            SIGNS[None, :, :, None, None] > 0, raw[:, None], reverse(raw)[:, None]
        )
        .flatten(0, 1)
        .flatten(1, 2)
    )


def coeff(content):
    c = content.reshape(-1, 16, content.shape[-1])
    centered = c - c.mean(1, keepdim=True)
    var = centered.square().sum(-1).mean(-1)
    h = W.T.to(c) @ centered / 16
    return h, var


def measures(content):
    h, var = coeff(content)
    v = h / (var[:, None, None] / 15 + 1e-12).sqrt()
    return v, h.square().sum((-2, -1)) / var.clamp_min(1e-12)


def objective(z, kind, phase, step):
    if kind == "shuffle":
        g = torch.Generator().manual_seed(69000 + step)
        perm = torch.rand(len(z), 6, generator=g).argsort(-1)
        z = z[torch.arange(len(z))[:, None], perm]
    if kind == "within":
        return ((z @ z.transpose(-1, -2) - EYE).square().sum((-2, -1)) / 6).mean()
    if kind == "signed":
        z = z * phase[..., None]
    gram = torch.einsum("bid,ajd->baij", z, z)
    if kind != "signed":
        gram = gram.abs()
    return (gram - EYE).square().sum((-2, -1)).mean() / 6


@torch.no_grad()
def axis_report(c, phase):
    z, energy = measures(c)
    gram = z @ z.transpose(-2, -1)
    rank = gram.diagonal(dim1=-2, dim2=-1).sum(-1).square() / gram.square().sum(
        (-2, -1)
    ).clamp_min(1e-20)
    d = F.normalize(z, dim=-1)
    a, b = d.chunk(2)
    u, v = phase.chunk(2)
    sim = (a * b).sum(-1)
    unrelated = (a * b.roll(1, 1)).sum(-1)
    return dict(
        share=energy.mean().item(),
        rank=rank.mean().item(),
        axis=sim.abs().mean().item(),
        other=unrelated.abs().mean().item(),
        oriented=(sim * u * v).mean().item(),
        shared_loss=objective(z, "shared", phase, 0).item(),
    )


def episodes(n, seed, fn):
    # For each pairing select an independently generated key, parallel query and opposite query.
    raw = sources(n * 9, seed)
    g = torch.Generator().manual_seed(seed + 1)
    flip = torch.randint(0, 2, (n, 1, 3, 1), generator=g) * 2 - 1
    desired = (
        CLASSES[None, None] * flip * torch.tensor([1, 1, -1])[None, :, None, None]
    ).reshape(-1, 4)
    q = torch.where((fn(raw) == desired)[..., None, None], raw, reverse(raw))
    if not torch.equal(fn(q), desired):
        raise ValueError("ambiguous orientation")
    return q.flatten(1, 2)


def retrieval(c):
    # Same three keys in each episode. Exact ties receive fractional credit.
    v = F.normalize(c.double(), dim=-1).reshape(-1, 3, 3, c.shape[-1])
    sim = v[:, 1:] @ v[:, :1].transpose(-2, -1)
    best = (sim == sim.amax(-1, keepdim=True)).double()
    credit = (best / best.sum(-1, keepdim=True)).diagonal(dim1=-2, dim2=-1)
    stay = credit.prod(1)
    switch = credit * credit.roll(1, -1)
    return dict(
        parallel=credit[:, 0].mean().item(),
        opposite=credit[:, 1].mean().item(),
        both=stay.mean().item(),
        switch=switch.mean().item(),
        avg=credit.mean().item(),
        ties=(best.sum(-1) > 1).double().mean().item(),
        episode=credit.mean((1, 2)),
    )
