"""One physical output, common feature/path/turn objectives for both parameterizations."""

import torch
from torch.nn import functional as F
from .common import DESIGN, EVALUATION
from .prices import local_features

LABELS = ("reconstruction", "difference", "similarity", "masked_reconstruction")


def per_window(pred, target, mask, scales, feature_scales=None, target_features=None):
    if feature_scales is None:
        feature_scales = pred.new_ones(4)
    if target_features is None:
        target_features = local_features(target)
    fs = feature_scales[:, None, :] if feature_scales.ndim == 2 else feature_scales
    ps = scales[:, 0:1] if scales.ndim == 2 else scales[0]
    rs = scales[:, 4:5] if scales.ndim == 2 else scales[4]
    features = local_features(pred)
    errors = F.smooth_l1_loss(features / fs, target_features / fs, reduction="none")
    # Four field budgets, each averaged over its own valid positions. First gap has no target.
    local = (errors[..., :3].mean(1).sum(1) + errors[:, 1:, 3].mean(1)) / 4
    path = F.smooth_l1_loss(
        pred[..., 0] / ps, target[..., 0] / ps, reduction="none"
    ).mean(1)
    delta, truth = torch.diff(pred[..., 0], dim=1), torch.diff(target[..., 0], dim=1)
    residual = F.smooth_l1_loss(delta / rs, truth / rs, reduction="none")
    n_turn, n_other = mask.sum(1), (~mask).sum(1)
    margin = (truth.abs() + EVALUATION["turn_deadband_log_bp"]) / 2
    shortfall = F.relu(margin - truth.sign() * delta) / rs
    m = DESIGN["turn_margin_share"]
    turn = (((1 - m) * residual + m * shortfall) * mask).sum(1) / n_turn.clamp_min(1)
    other = (residual * ~mask).sum(1) / n_other.clamp_min(1)
    share = DESIGN["turn_edge_share"]
    edges = torch.where(
        n_turn == 0,
        other,
        torch.where(n_other == 0, turn, share * turn + (1 - share) * other),
    )
    return torch.stack((local, path, edges), dim=-1)
