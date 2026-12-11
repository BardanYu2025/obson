"""A training-only fit control on four fixed one-minute windows, independent of both formal seeds."""

import gc
import json
import numpy as np
import torch

from .common import DESIGN, ROOT, save_json
from .inference import reconstruct
from .runtime import init, update
from .score import metrics, score


def fixed_pairs(market):
    addresses = []
    products = set()
    for i, offset in market.panel("train", 1, 256):
        product, _, _, split, _, length = market.runs[i]
        if split == "train" and product not in products and offset + 513 <= length:
            addresses.append([i, offset])
            products.add(product)
            if len(addresses) == 4:
                return addresses
    raise ValueError("Insufficient distinct training contracts for fit control")


def probe_metrics(net, market, addresses, device):
    panel = [(i, off) for i, off in addresses]
    actual = np.stack([market.get(a, 512)["value"][:, :4] for a in panel])
    anchor = actual[:, 0, 0]
    pred = reconstruct(net.eval(), market, panel, anchor, device)
    wrong = np.roll(pred / anchor[:, None, None], 1, axis=0) * anchor[:, None, None]
    result = {}
    for tag, y in (("correct_state", pred), ("rotated_state", wrong)):
        m = metrics(np.stack([score(a, b) for a, b in zip(actual, y)]).sum((0, 1)))
        result[tag] = {
            k: m[k]
            for k in (
                "n",
                "price_mae_bp",
                "four_hit_rate",
                "upper_mae_bp",
                "lower_mae_bp",
                "peak",
                "valley",
                "peak_precision",
                "valley_precision",
                "peak_recall",
                "valley_recall",
                "flat_false_rate",
                "trend_false_rate",
            )
        }
    return result


def run_probe(market, work, identity, micro, device):
    path = work / "fit-control.json"
    if path.is_file():
        if json.loads(path.read_text())["identity"] != identity:
            raise ValueError("Fit control identity mismatch")
        return json.loads(path.read_text())
    source = json.loads((ROOT / "configs/probe.json").read_text())
    if source["catalog"] != market.receipt or source["pairs"] != fixed_pairs(market):
        raise ValueError("Training-only probe source changed")
    addresses = [tuple(a) for a in source["pairs"]]
    net, opt = init(
        DESIGN["probe_seed"],
        device,
        identity.get("arm", "local"),
        identity.get("loss_weights"),
    )
    before = probe_metrics(net, market, addresses, device)
    net.train()
    for step in range(1, DESIGN["probe_steps"] + 1):
        update(
            net,
            opt,
            market,
            step,
            min(micro, len(addresses)),
            device,
            addresses=addresses,
            learning_rate=DESIGN["lr"] * min(1.0, step / 16),
        )
    after = probe_metrics(net, market, addresses, device)
    m = after["correct_state"]
    control_checks = {
        "price_better_than_initial_and_rotated": all(
            m["price_mae_bp"] < ref["price_mae_bp"]
            for ref in (before["correct_state"], after["rotated_state"])
        ),
        "both_turn_classes_readable": all(
            (m[k + "_precision"] or 0) >= DESIGN["turn_precision"]
            and (m[k + "_recall"] or 0) >= DESIGN["turn_recall"]
            for k in ("peak", "valley")
        ),
        "recall_better_than_rotated": all(
            (m[k + "_recall"] or 0) > (after["rotated_state"][k + "_recall"] or 0)
            for k in ("peak", "valley")
        ),
    }
    save_json(
        path,
        {
            "identity": identity,
            "seen_window_checks": control_checks,
            "seen_window_fit": all(control_checks.values()),
            "steps": DESIGN["probe_steps"],
            "train_pairs": addresses,
            "before": before,
            "after": after,
            "selection_use": False,
        },
    )
    print(
        "Training-only 4-window fit control completed; both formal seeds start fresh",
        flush=True,
    )
    del opt, net
    gc.collect()
    torch.cuda.empty_cache()
    return json.loads(path.read_text())
