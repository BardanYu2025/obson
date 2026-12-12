"""A fixed number of updates. Wall time has no effect on resume or export."""

from .common import DESIGN


def training_steps(identity):
    steps = identity["training_steps"]
    if steps not in DESIGN["step_tiers"]:
        raise ValueError("Checkpoint target differs from the locked training plan")
    return steps
