"""One training-only numerical calibration, frozen and shared by all four runs."""

import gc
import hashlib
import json

import numpy as np
import torch

from .common import DESIGN, save_json
from .prices import batch
from .loss import loss_terms, LABELS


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
        or values.shape[1] != 3
        or not np.isfinite(values).all()
        or (values <= 0).any()
    ):
        raise ValueError("Calibration needs finite nonzero signals for every task")
    medians = np.median(values, axis=0)
    limit = DESIGN["balance_ratio_limit"]
    multiplier = np.clip(np.median(medians) / medians, 1 / limit, limit)
    weights = np.asarray(DESIGN["loss_weights"]) * multiplier
    return (weights / weights.sum()).tolist(), medians.tolist(), multiplier.tolist()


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
            squared = np.zeros(3)
            # Each state is independent here: sum squared full-batch-scaled z derivatives.
            for i in range(0, len(addresses), 1):
                b = batch(market, addresses[i : i + 1], True, device)
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.bfloat16,
                    enabled=device.type == "cuda",
                ):
                    terms, z = loss_terms(net, b)
                for j in range(3):
                    g = torch.autograd.grad(
                        terms[j] / len(addresses), z, retain_graph=True
                    )[0]
                    squared[j] += float(g.double().square().sum())
            measurements.append(
                {
                    "arm": arm,
                    "training_step_addresses": step,
                    "norms": np.sqrt(squared).tolist(),
                }
            )
        del net, opt
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if len(set(initialization.values())) != 1:
        raise ValueError(
            "The two arms do not share exactly the same learned initialization"
        )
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
    print("Locked common feature/path/turn weights:", weights, flush=True)
    return result
