"""Per-window budgets for level, shape and signed adjacent moves, all on one physical output."""

import torch
from torch.nn import functional as F
from .common import DESIGN, EVALUATION


def per_window(pred, target, mask, scales):
    error = F.smooth_l1_loss(pred / scales[:4], target / scales[:4], reduction="none")
    path = error[..., 0].mean(1)
    shape = error[..., 1:].mean((1, 2))
    delta = torch.diff(pred[..., 0], dim=1)
    truth = torch.diff(target[..., 0], dim=1)
    residual = F.smooth_l1_loss(delta / scales[4], truth / scales[4], reduction="none")
    n_turn = mask.sum(1)
    n_other = (~mask).sum(1)
    # A signed margin spends part of the same turning-edge budget on crossing the
    # scoring deadband. Exact measured legs have zero penalty, even near threshold.
    margin = (truth.abs() + EVALUATION["turn_deadband_log_bp"]) / 2
    shortfall = F.relu(margin - truth.sign() * delta) / scales[4]
    m = DESIGN["turn_margin_share"]
    turn_residual = (1 - m) * residual + m * shortfall
    turn = (turn_residual * mask).sum(1) / n_turn.clamp_min(1)
    other = (residual * ~mask).sum(1) / n_other.clamp_min(1)
    share = DESIGN["turn_edge_share"]
    edges = torch.where(
        n_turn == 0,
        other,
        torch.where(n_other == 0, turn, share * turn + (1 - share) * other),
    )
    return torch.stack((path, shape, edges), dim=-1)


def mixed_loss(net, batch, audit=None):
    z = net.encoder(batch["x"])
    fields = net.decode(z)
    terms = per_window(fields, batch["target"], batch["turn_edges"], net.scales).mean(0)
    weights = terms.new_tensor(DESIGN["loss_weights"])
    if audit is not None:
        for label, term in zip(("level", "shape", "signed_edges"), terms):
            norm = torch.autograd.grad(term, z, retain_graph=True)[0].float().norm()
            if not torch.isfinite(norm) or norm <= 0:
                raise ValueError(
                    f"Missing finite nonzero {label} gradient at the bottleneck"
                )
            audit[label + "_to_state_norm"] = float(norm)
    return (weights * terms).sum(), terms.detach()
