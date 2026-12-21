"""Training signals are relative prices, holes, entering observations and pair identity only."""

import math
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


def opposite(values):
    return values.reshape(len(values) // 2, 2, -1).flip(1).flatten(0, 1)


def change_target(x):
    # For a common incoming return v, compare two background displacements.
    # The product is the cross term of squared normalized displacement / 2.
    idx = [-1 - k for k in CFG["context_horizons"]]
    history = -timeline(x)[:, idx, 0].float()
    scale = x.new_tensor(CFG["context_horizons"]).sqrt() * 150
    u = history / (scale + history.abs())
    v = x[:, -1, :1] / (150 + x[:, -1, :1].abs())
    return (u - opposite(u)) * v


def same_new_bar(r, zero, cross):
    # flip the swapped view back: same update on the other history
    return (r - zero) - opposite(cross - zero)


def loss(net, batch, arm, components=None, probe=None, atten=1.0):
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
    entering = net.delta(torch.cat((r - zero, pre - empty)))
    truth = torch.asinh(x[:, -1] / 150).repeat(2, 1)
    reconstruction = cost(entering, truth)
    contrast = net.change(same_new_bar(r, zero, cross))
    goal = change_target(x)
    change = cost(contrast, goal)
    if probe is not None:
        probe.extend(
            [
                (y.detach(), target),
                (entering.detach(), truth),
                (contrast.detach(), goal),
            ]
        )
    a, b = CFG["delta_mix"]
    delta = a * reconstruction + b * change
    if atten != 1:
        delta = delta.detach() + atten * (delta - delta.detach())
    if components is not None:
        components.extend((reconstruction, change))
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
    hidden = net.blank(masked)
    mtarget = torch.asinh(b / 100)
    mask = cost(hidden, mtarget)
    # Both combinations have valid geometric targets, regardless of which occurred.
    feed = torch.cat((r, cross))
    scores = net.relate(feed if relate else feed.detach())
    target = contour(torch.cat((x, alt)))
    if probe is not None:
        probe.extend([(hidden.detach(), mtarget), (scores.detach(), target)])
    left, right = (scores - target).chunk(2)
    relation = 0.75 * cost(scores, target) + 0.25 * cost(
        paired(left - right).sum(1), torch.zeros_like(paired(left - right)[:, 0])
    )
    paired_input = r - cross
    s = net.pair(paired_input if natural else paired_input.detach())
    match = F.softplus(-paired(s).sum(1)).mean()
    return torch.stack((path, delta, mask, relation, match))


def flatten(items):
    return torch.cat([p.reshape(-1) for p in items])


def update(net, opt, batch, arm, inspect=False, weights=None, probe=None, atten=1.0):
    opt.zero_grad(set_to_none=True)
    mix = []
    terms = loss(net, batch, arm, mix, probe, atten)
    parts = net.parts()
    trunk = parts[0]
    # Differentiate the actual five terms at this step, before clipping.
    # autograd.grad does not populate .grad. Only the ordinary joint backward updates weights.
    w = terms.new_tensor(CFG["weights"] if weights is None else weights)

    def grad(t):
        return flatten(torch.autograd.grad(t, trunk, retain_graph=True))

    delta = (
        torch.stack([grad(t) for t in mix])
        * w.new_tensor(CFG["delta_mix"])[:, None]
        * atten
    )
    gs = torch.stack(
        [grad(t) if i != 1 else delta.sum(0) for i, t in enumerate(terms.unbind())]
    )
    g = gs * w[:, None]
    (terms @ w).backward()
    with torch.no_grad():
        total = flatten([p.grad for p in trunk])
        error = (g.sum(0) - total).abs().max()
        gram = g.double() @ g.double().T
        norms = gram.diag().clamp_min(0).sqrt()
        shares = norms / norms.sum().clamp_min(1e-30)
        signed = (
            g.double() @ total.double()
        ) / total.double().square().sum().clamp_min(1e-30)
        before = flatten(trunk)
        clipped = torch.stack(
            [
                torch.nn.utils.clip_grad_norm_(pg, CFG["clip"], error_if_nonfinite=True)
                for pg in parts
            ]
        )
        opt.step()
        descent = -(g.double() @ (flatten(trunk) - before).double())
        row = flatten(
            [
                terms,
                clipped,
                norms,
                shares,
                signed,
                gram,
                descent,
                error,
                *mix,
                (delta * w[1]).double().norm(dim=1),
            ]
        ).tolist()
        if not all(map(math.isfinite, row)):
            raise ArithmeticError("nonfinite diagnostics")
        if row[56] > 2e-5 * (1 + row[5]):
            raise ArithmeticError(
                ("task gradients disagree with joint backward", row[56])
            )
        if any(
            (not enabled) and row[11 + i] != 0
            for i, enabled in enumerate([True, True, True, *arm])
        ):
            raise ArithmeticError("closed gradient gate")
        return row, gs.norm(dim=1).tolist() if inspect else []
