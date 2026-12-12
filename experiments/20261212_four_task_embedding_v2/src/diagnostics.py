"""Fixed train/development task diagnostics; never used for model selection."""

import numpy as np
import torch
from torch.nn import functional as F
from .common import DESIGN, atomic, save_json
from .joint import (
    training_batch,
    difference,
    similarity,
    masked_reconstruction,
)
from .loss import LABELS, per_window


@torch.no_grad()
def task_diagnostics(
    net, market, device, folder, step, addresses=None, split="train", stem=None
):
    addresses = market.training(113) if addresses is None else addresses
    destination = folder / "tasks" if stem is None else folder
    stem = str(step) if stem is None else stem
    b = training_batch(market, addresses, 113, device)
    chunk = 2
    with torch.autocast(
        device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        z = torch.cat([net.encoder(x) for x in b["x"].split(chunk)])
        zm = torch.cat([net.encoder(x) for x in b["masked_x"].split(chunk)])
        pred = torch.cat([net.decode(x) for x in z.split(chunk)])
        masked = torch.cat([net.decode(x) for x in zm.split(chunk)])
        n = len(z) // 2
        delta = net.difference(z[n:] - z[:n])
        target = torch.stack((b["x"][n:, -1, :4], b["x"][:n, 0, :4]), dim=1)
        err = (delta - target).abs().mean(0)
        a, c = net.similarity(z), net.similarity(zm)
        ix = b["period_index"]
        components = per_window(
            pred,
            b["target"],
            b["turn_edges"],
            net.period_loss_scales[ix],
            net.period_feature_scales[ix],
            b["x"][..., :4],
        ).mean(0)
        task_values = [
            float(
                (
                    components * components.new_tensor(DESIGN["reconstruction_weights"])
                ).sum()
            ),
            float(difference(net, z[:n], z[n:], b)),
            float(similarity(net, z, zm)),
        ]
        mask_value = sum(
            float(
                masked_reconstruction(
                    net, zm[i : i + chunk], {k: v[i : i + chunk] for k, v in b.items()}
                )
            )
            * len(zm[i : i + chunk])
            / len(zm)
            for i in range(0, len(zm), chunk)
        )
        task_values.append(mask_value)
    # Aux task successes do not replace the held-out full-window price verdict.
    report = {
        "split": split,
        "selection_use": False,
        "addresses": addresses,
        "fixed_mask_step": 113,
        "tasks": list(LABELS),
        "unweighted_losses": task_values,
        "reconstruction_local_path_turn": components.cpu().tolist(),
        "difference_entering_feature_mae": err[0].cpu().tolist(),
        "difference_exiting_shape_mae": err[1, :3].cpu().tolist(),
        "projection_clean_mask_cosine_mean": float(F.cosine_similarity(a, c).mean()),
        "projection_std_mean": float(a.std(0, unbiased=False).mean()),
        "state_std_mean": float(z.std(0, unbiased=False).mean()),
        "masked_bars_per_window": b["hidden"].sum(1).cpu().tolist(),
        "step": step,
    }
    save_json(destination / f"{stem}.json", report)
    with atomic(destination / f"{stem}.npz") as temp, temp.open("wb") as stream:
        np.savez_compressed(
            stream,
            addresses=addresses,
            hidden=b["hidden"].cpu().numpy(),
            z=z.cpu().numpy(),
            z_masked=zm.cpu().numpy(),
            true_fields=b["target"].cpu().numpy(),
            prediction_fields=pred.cpu().numpy(),
            masked_prediction_fields=masked.cpu().numpy(),
            delta_prediction=delta.cpu().numpy(),
            delta_target=target.cpu().numpy(),
        )


@torch.no_grad()
def development_diagnostics(net, market, device, destination):
    import json
    from .common import ROOT

    panel = json.loads((ROOT / "configs/panels.json").read_text())["development"]
    support = {}
    for period in (1, 5, 15):
        candidates = panel.get(str(period), {}).get("addresses", [])
        eligible = [(i, off) for i, off in candidates if off + 513 <= market.runs[i][5]]
        chosen = eligible[:16]
        support[str(period)] = {
            "available_pairs": len(eligible),
            "used_pairs": len(chosen),
            "selection_use": False,
            "status": "scored" if len(chosen) >= 2 else "insufficient_support",
        }
        if len(chosen) >= 2:
            task_diagnostics(
                net,
                market,
                device,
                destination,
                -1,
                chosen,
                "development",
                f"auxiliary-{period}",
            )
    save_json(destination / "auxiliary-support.json", support)
