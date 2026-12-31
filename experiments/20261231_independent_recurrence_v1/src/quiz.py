"""Independent high-low and midpoint challenges, withheld from all updates."""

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


def axial(c):
    v = F.normalize(c.double(), dim=-1).reshape(-1, 3, 3, c.shape[-1])
    sim = (v[:, 1:] @ v[:, :1].transpose(-2, -1)).abs()
    best = (sim == sim.amax(-1, keepdim=True)).double()
    return (best / best.sum(-1, keepdim=True)).diagonal(dim1=-2, dim2=-1).mean().item()
