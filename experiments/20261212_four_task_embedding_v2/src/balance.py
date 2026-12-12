"""One training-only numerical calibration, frozen and shared by both seeds."""

import hashlib

import numpy as np

from .common import DESIGN
from .loss import LABELS


def parameter_digest(net):
    digest = hashlib.sha256()
    for name, p in net.named_parameters():
        digest.update(name.encode())
        digest.update(str(tuple(p.shape)).encode())
        digest.update(p.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def balanced_weights(norms):
    values = np.asarray(norms, dtype=np.float64)
    if (
        values.ndim != 2
        or values.shape[1] != len(LABELS)
        or not np.isfinite(values).all()
        or (values <= 0).any()
    ):
        raise ValueError("Calibration needs finite nonzero signals for every task")
    medians = np.median(values, axis=0)
    limit = DESIGN["balance_ratio_limit"]
    multiplier = np.clip(np.median(medians) / medians, 1 / limit, limit)
    weights = np.asarray(DESIGN["loss_weights"]) * multiplier
    weights /= weights.sum()
    lower = np.array([0.5, 0.05, 0.05, 0.05])
    fixed = np.zeros(4, dtype=bool)
    result = np.zeros(4)
    for _ in range(4):
        free = ~fixed
        proposal = weights[free] / weights[free].sum() * (1 - result[fixed].sum())
        result[free] = proposal
        violating = free & (result < lower)
        if not violating.any():
            break
        result[violating] = lower[violating]
        fixed |= violating
    return result.tolist(), medians.tolist(), multiplier.tolist()
