"""One output, three supervision terms. All terms see the same batch."""

import torch
from network import fold


def price(y, x):
    e = y - x
    return (e.abs().sum() + (e[..., 1:] - e[..., :1]).abs().sum()) / (
        len(y) * (7 * y.size(1) - 1)
    )


def multiscale(predicted, original):
    y = predicted
    x = fold(original)
    terms = []
    for j in range(3):
        if j:
            y, x = fold(y), fold(x)
        terms.append(price(y, x))
    return torch.stack(terms).mean()


def tasks(net, x, arm):
    a, b, _ = net(x, arm)
    late = price(a[-1], x)
    earlier = price(torch.cat(a[:-1]), x.repeat(3, 1, 1))
    seg = [fold(y) for y in a] if arm == "R" else b
    return [late, earlier, multiscale(torch.cat(seg), x.repeat(4, 1, 1))]


def combined(terms, weights):
    return sum(t * w for t, w in zip(terms, weights, strict=True) if w)


def audit(net, batch, arm):
    ps = net.stem()
    terms = tasks(net, batch, arm)
    g = torch.stack(
        [
            torch.cat(
                [a.flatten() for a in torch.autograd.grad(term, ps, retain_graph=True)]
            )
            for term in terms
        ]
    )
    norms = g.norm(dim=1)
    if not torch.isfinite(g).all() or norms.min() <= 0:
        raise ValueError("no shared gradient")
    unit = g / norms[:, None]
    return dict(
        loss=[float(t.detach()) for t in terms],
        norms=norms.tolist(),
        cosine=(unit @ unit.T).tolist(),
    )
