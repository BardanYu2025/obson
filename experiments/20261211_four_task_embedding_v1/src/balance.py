"""One training-only numerical calibration, frozen and shared by both seeds."""

import gc
import hashlib
import json

import numpy as np
import torch

from .common import DESIGN, save_json
from .loss import LABELS
from .joint import training_batch, state_values, task_backward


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


def calibrate(market, work, identity, device):
    path = work / "loss-balance.json"
    if path.is_file():
        old = json.loads(path.read_text())
        if old["identity"] != identity:
            raise ValueError("Loss calibration belongs to a different source")
        values = [v["norms"] for v in old["measurements"]]
        if balanced_weights(values)[0] != old["weights"]:
            raise ValueError("Immutable loss calibration changed")
        return old
    from .runtime import init

    measurements, initialization = [], {}
    # Fixed independent seed, no optimizer updates and no development labels.
    for arm in DESIGN["arms"]:
        net, opt = init(DESIGN["balance_seed"], device, arm)
        initialization[arm] = parameter_digest(net)
        for step in DESIGN["balance_steps"]:
            addresses = market.training(step)
            opt.zero_grad(set_to_none=True)
            b = training_batch(market, addresses, step, device)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
                cache_enabled=False,
            ):
                states = state_values(net, b, 2)
                norms = []
                for task in range(len(LABELS)):
                    opt.zero_grad(set_to_none=True)
                    _, grad = task_backward(net, b, states, task, 1.0, 2, replay=False)
                    norms.append(float(grad.double().norm()))
            measurements.append(
                {
                    "arm": arm,
                    "training_step_addresses": step,
                    "norms": norms,
                }
            )
        del net, opt
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if len(set(initialization.values())) != 1:
        raise ValueError("Calibration initialization identity mismatch")
    weights, medians, multiplier = balanced_weights([v["norms"] for v in measurements])
    result = {
        "identity": identity,
        "split": "train",
        "optimizer_updates": 0,
        "tasks": list(LABELS),
        "measurements": measurements,
        "initial_parameter_sha256": initialization,
        "median_state_norms": medians,
        "bounded_multipliers": multiplier,
        "weights": weights,
        "interpretation": "Initial numerical scale calibration only; shared fixed objective, not proof of balanced learning or absence of conflicts.",
    }
    save_json(path, result)
    print(
        "Locked mandatory reconstruction/difference/similarity/mask weights:",
        weights,
        flush=True,
    )
    return result
