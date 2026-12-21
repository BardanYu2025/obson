"""Training signals are relative prices, holes, entering observations and pair identity only."""

import torch
from torch.nn import functional as F
from .attention import timeline
from .data import clear, CFG


def contour(q):
    # No extremes over an interval, trading rules or pattern names.
    p = timeline(q).float()
    t = p[:, -1:]
    dist = torch.stack(
        (
            p[:, :, 1] - t[:, :, 3],
            p[:, :, 2] - t[:, :, 3],
            p[:, :, 1] - t[:, :, 1],
            p[:, :, 2] - t[:, :, 2],
        ),
        -1,
    )
    # Raster of signed soft comparisons. Exclude current from historical bins.
    y = dist[:, :-1] / (125 + dist[:, :-1].abs())
    v = torch.cat(
        (
            y[:, :480].reshape(len(q), 15, 32, 4).mean(2),
            y[:, 480:].mean(1, keepdim=True),
        ),
        1,
    )
    return v.flatten(1)


def cost(p, y):
    return F.smooth_l1_loss(p, y, beta=0.2)


def paired(x):
    return x.reshape(len(x) // 2, 2, -1)


def loss(net, batch, arm):
    relate, natural = arm
    spatial = True
    x, prefix, valid, seen = batch
    n = len(x)
    neutral = x.clone()
    neutral[:, -1] = 0
    blank = clear(x, seen)
    alt = x.clone()
    alt[:, -1] = x[torch.arange(n, device=x.device) ^ 1, -1]
    padded = prefix.clone()
    padded[:, -1] = 0
    full = torch.ones_like(valid)
    valid6 = torch.cat([full, full, full, seen, valid, valid])
    z = net(torch.cat((x, neutral, alt, blank, prefix, padded)), spatial, valid6)
    r, zero, cross, masked, pre, empty = net.read(z).chunk(6)
    p = timeline(x).float()
    target = torch.asinh(p / 800).reshape(n, 16, 32, 4).mean(2).flatten(1)
    y = net.path(r)
    path = 0.8 * cost(y, target) + 0.2 * cost(
        y.reshape(n, 16, 4).diff(dim=1), target.reshape(n, 16, 4).diff(dim=1)
    )
    # The terminal row is excluded from read(). For aligned prefixes the old gap cancels.
    delta = cost(
        net.delta(torch.cat((r - zero, pre - empty))),
        torch.asinh(x[:, -1] / 150).repeat(2, 1),
    )
    # Hidden interval target only. Contiguous, strictly interior, displacement starts at its own open.
    hole = ~seen
    length = hole.sum(1).float()
    local = x[:, :, 0] * hole
    first = hole.long().argmax(1)
    local[torch.arange(n, device=x.device), first] -= x[
        torch.arange(n, device=x.device), first, 1
    ]
    b = torch.stack(
        (
            local.sum(1) / length.sqrt(),
            local.abs().sum(1) / length,
            (x[:, :, 2] * hole).sum(1) / length,
            (x[:, :, 3] * hole).sum(1) / length,
        ),
        1,
    )
    mask = cost(net.blank(masked), torch.asinh(b / 100))
    # Both combinations have valid geometric targets, regardless of which occurred.
    feed = torch.cat((r, cross))
    scores = net.relate(feed if relate else feed.detach())
    target = contour(torch.cat((x, alt)))
    left, right = (scores - target).chunk(2)
    relation = 0.75 * cost(scores, target) + 0.25 * cost(
        paired(left - right).sum(1), torch.zeros_like(paired(left - right)[:, 0])
    )
    paired_input = r - cross
    s = net.pair(paired_input if natural else paired_input.detach())
    match = F.softplus(-paired(s).sum(1)).mean()
    return torch.stack((path, delta, mask, relation, match))


def update(net, opt, batch, arm, inspect=False):
    opt.zero_grad(set_to_none=True)
    terms = loss(net, batch, arm)
    audit = []
    if inspect:
        for term in terms.unbind():
            gs = torch.autograd.grad(
                term, net.parts()[0], retain_graph=True, allow_unused=True
            )
            audit.append(
                sum(float(g.square().sum()) for g in gs if g is not None) ** 0.5
            )
    (terms @ terms.new_tensor(CFG["weights"])).backward()
    norms = [
        float(
            torch.nn.utils.clip_grad_norm_(group, CFG["clip"], error_if_nonfinite=True)
        )
        for group in net.parts()
    ]
    opt.step()
    return terms.detach().tolist() + norms, audit
