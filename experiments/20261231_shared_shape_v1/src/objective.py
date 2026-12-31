import torch
import torch.nn.functional as F


def price(y, x):
    e = y - x
    return (e.abs().sum() + (e[..., 1:] - e[..., :1]).abs().sum()) / (
        len(y) * (7 * y.size(1) - 1)
    )


# P only prices, S signed alignment, B both orientations, U unrelated,
# J square inner product. Retrieval still uses the original, single vector.
ARMS = "PSBUJ"


def twins(seed, n=8):
    """No market records or order labels. Two observations of one continuous random walk."""
    g = torch.Generator().manual_seed(seed)

    def draw(*shape):
        return torch.randn(*shape, generator=g, dtype=torch.float64)

    # Within an episode every candidate has the same boundary condition.
    w = (4, 8, 16, 32)[seed % 4]
    signal = draw(1, n, 32 // w, w)
    u = signal + 0.6 * draw(2, n, 32 // w, w)
    if w < 32:
        u = u - u.mean(-1, keepdim=True)
    d = u.flatten(-2) * torch.exp(0.42 * draw(2, n, 1).clamp(-2, 2))
    c = d.cumsum(-1)
    o = F.pad(c[..., :-1], (1, 0))
    hi = torch.maximum(o, c) + 0.4 * draw(*d.size()).abs()
    lo = torch.minimum(o, c) - 0.4 * draw(*d.size()).abs()
    raw = torch.stack([o, hi, lo, c], -1)
    s = (hi - lo).mean(-1)
    x = (raw / s[..., None, None]).float()
    return torch.stack([x, reflect(x)], 1).flatten(0, 2)


def reflect(x):
    return -x[..., [0, 2, 1, 3]]


def grid(c):
    v = F.normalize(c, dim=-1).reshape(2, 2, -1, c.shape[-1])
    q, k = v.unbind()
    return q[:, None] @ k.transpose(-1, -2)[None]


def relation(c, arm):
    sim = grid(c)
    if arm == "U":
        sim = sim.roll(1, -1)
    if arm == "J":
        sim = sim.square()
    loss = (
        -(F.log_softmax(8 * sim, -1) + F.log_softmax(8 * sim, -2))
        .diagonal(dim1=-2, dim2=-1)
        .mean(-1)
        / 2
    )
    if arm == "S":
        return loss.diagonal().mean()
    if arm not in ARMS:
        raise ValueError(arm)
    return loss.mean()


def terms(net, x, arm):
    y, c = net(x)
    # First half are unchanged original prices and local edits. No retrieval label there.
    return price(y, x), relation(c[len(c) // 2 :], arm)


def audit(net, x, arm):
    ps = net.groups()[0]
    a, b = terms(net, x, arm)

    def vector(loss):
        parts = torch.autograd.grad(loss, ps, retain_graph=True, allow_unused=True)
        return torch.cat(
            [
                (torch.zeros_like(p) if g is None else g).flatten()
                for p, g in zip(ps, parts, strict=True)
            ]
        )

    p, r = vector(a), vector(b)
    if not torch.isfinite(p + r).all() or min(p.norm(), r.norm()) <= 0:
        raise ValueError("unusable gradient")
    return dict(
        price=float(p.norm()),
        relation=float(r.norm()),
        cosine=float(p @ r / (p.norm() * r.norm())),
    )
