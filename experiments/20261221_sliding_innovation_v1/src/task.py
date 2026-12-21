import torch
from torch.nn import functional as F


def gated(x, on):
    return x if on else x.detach()


def loss(net, batch, arm):
    q, hidden, visible, w = batch
    z, h, y = net(q, True)
    t = q / 128
    p = net.fast(z / 128)
    e = p[:, :, 0] - t[:, :, 0]
    path = [e.reshape(len(q), -1, k).sum(-1) / k**0.5 for k in (8, 32, 128, 512)]
    price = (
        0.65 * F.smooth_l1_loss(p, t)
        + 0.15 * F.smooth_l1_loss(e.diff(dim=1), torch.zeros_like(e[:, 1:]))
        + 0.20 * sum(F.smooth_l1_loss(a, torch.zeros_like(a)) for a in path) / 4
    )
    # Only the changed context row. Neither endpoint fields nor either complete state.
    d = net.prefix(h, y, q[:, :, 2:])
    diff = F.smooth_l1_loss(net.difference(gated(d, arm >= 1) / 128), t[:, 1:])
    # No label outside the window. Only interior holes and visible neighbors.
    masked = gated(net(hidden), arm >= 1) / 128
    parts = masked.reshape(len(q), -1, w, 4).mean(2)
    present = visible[:, ::w]
    # Nearest flanking VISIBLE group on either side (holes are at most two groups).
    valid = ~present[:, 2:-2]
    left = torch.where(present[:, 1:-3, None], parts[:, 1:-3], parts[:, :-4])
    right = torch.where(present[:, 3:-1, None], parts[:, 3:-1], parts[:, 4:])
    target = t.reshape(len(q), -1, w, 4)
    r = target[:, :, :, 0].clone()
    r[:, :, 0] -= target[:, :, 0, 1]
    label = torch.stack((r.sum(2) / w**0.5, r.abs().mean(2)), -1)
    pred = net.blind(torch.cat((left, right), -1))
    mask = F.smooth_l1_loss(pred[valid], label[:, 2:-2][valid])
    # Two backgrounds, two events. The interaction cancels every additive shortcut.
    real, alt = net.scores(z[:, :, 2:], h, y, arm >= 2)
    margin = (real - alt).reshape(len(q) // 2, 2, -1).sum(1)
    pair = F.softplus(-margin).mean()
    return torch.stack((price, diff, mask, pair))
