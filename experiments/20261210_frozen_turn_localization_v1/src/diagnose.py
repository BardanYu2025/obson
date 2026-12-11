"""Frozen forward, training-only ridge fits, and retrospective comparisons on the original panel."""

import gc
import json

import numpy as np
import torch

from .common import atomic, save_json, sha
from .market import HI, LO, input_oracle, returns
from .parents import load_parent, verify_reference
from .prices import price_inputs
from .readout import fit, packed_control, predict
from .scoring import STAGES, assess, turns
from .taps import extract


def observe_prices(market, addresses, split):
    parts = []
    largest = 0.0
    for i in range(0, len(addresses), 64):
        rows = np.stack([market.get(a, split) for a in addresses[i : i + 64]])
        q = rows["value"][..., :4]
        target = returns(q)
        x = price_inputs(q, rows["time"], np.ones(len(q), dtype=int))
        largest = max(largest, float(np.abs(input_oracle(x) - target).max()))
        parts.append(target)
    return np.concatenate(parts), largest


def primary(all_moves):
    return all_moves[:, LO : HI - 1]


def development(net, market, panel, reference, device):
    rows = panel["addresses"]
    keep = np.array(panel["inside"], dtype=bool)
    valid = np.array([d is not None for d in panel["donors"]])
    donors = [d for d in panel["donors"] if d is not None]
    anchors = np.array([market.get(a, "development")["value"][0, 0] for a in rows])
    out = []
    edges = []
    replay = []
    # Same original CUDA forward batch shape/order, same target opening anchors for donors.
    for addrs, ref, anc, subset in (
        (rows, reference[0], anchors, keep),
        (donors, reference[1][valid], anchors[valid], keep[valid]),
    ):
        tapped, err = extract(
            net, market, addrs, "development", device, ref, anc, batch_size=2
        )
        out.append(
            {k: v[torch.as_tensor(subset, device=device)] for k, v in tapped.items()}
        )
        edges.append(primary(returns(ref[subset])))
        replay.append(err)
    return out, edges, replay


def audit_seed(folder, identity, seed):
    receipt = json.loads((folder / "complete.json").read_text())
    if (
        receipt["identity"] != identity
        or receipt["seed"] != seed
        or set(receipt["members"]) != {"paired.npz", "readouts.pt", "scores.json"}
    ):
        raise ValueError("Different release, runtime or frozen inputs in seed output")
    for name, digest in receipt["members"].items():
        if sha(folder / name) != digest:
            raise ValueError(f"Incomplete seed asset {folder / name}")
    return receipt


def preflight_seed(seed, checkpoint, history, market, panel, device):
    net = load_parent(checkpoint, seed, device)
    correct, wrong = verify_reference(history, panel, market)
    rows = panel["addresses"][:2]
    valid = [i for i, d in enumerate(panel["donors"]) if d is not None][:2]
    for group, ref, target in (
        (rows, correct[:2], rows),
        (
            [panel["donors"][i] for i in valid],
            wrong[valid],
            [panel["addresses"][i] for i in valid],
        ),
    ):
        anchors = np.array(
            [market.get(a, "development")["value"][0, 0] for a in target]
        )
        taps, _ = extract(net, market, group, "development", device, ref, anchors)
        if (
            taps["local"].shape[1:] != (HI - LO, 1024)
            or taps["last"].shape[1:] != (1024,)
            or taps["z"].shape[1:] != (768,)
        ):
            raise ValueError("Unexpected 96G tap geometry")


def run_seed(
    seed,
    ckpt,
    ref_path,
    market,
    fitted,
    panel,
    folder,
    identity,
    device,
    replay_only=False,
):
    keep = np.array(panel["inside"], dtype=bool)
    addresses = [a for a, k in zip(panel["addresses"], keep) if k]
    donors = [a for a, k in zip(panel["donors"], keep) if k]
    eval_moves, raw_error = observe_prices(market, addresses, "development")
    other_moves, other_error = observe_prices(market, donors, "development")
    truth = primary(eval_moves)
    net = load_parent(ckpt, seed, device)
    reference = verify_reference(ref_path, panel, market)
    samples, decoded, replay_errors = development(net, market, panel, reference, device)
    print(
        f"Seed {seed}: original OHLC and wrong-history OHLC replayed (max quote errors {replay_errors} bp)",
        flush=True,
    )
    if replay_only:
        states = torch.load(
            folder / "readouts.pt", weights_only=True, map_location="cpu"
        )
    else:
        print(f"Seed {seed}: reading {len(fitted)} frozen fit windows", flush=True)
        fit_moves, fit_error = observe_prices(market, fitted, "train")
        train, _ = extract(net, market, fitted, "train", device)
    del net
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    def packed_tensor(moves):
        return torch.as_tensor(
            packed_control(moves), device=device, dtype=torch.float32
        )

    if not replay_only:
        states = {}
        train["packed"] = packed_tensor(fit_moves)
        y = torch.as_tensor(primary(fit_moves), device=device, dtype=torch.float64)
        for name in ("packed", "local", "last", "z"):
            print(f"Seed {seed}: fitting {name} on training windows only", flush=True)
            states[name] = fit(train.pop(name), y, local=name == "local")
        with atomic(folder / "readouts.pt") as tmp:
            torch.save(states, tmp)
    direct, wrong = {}, {}
    for data, d, output, moves in zip(
        samples, decoded, (direct, wrong), (eval_moves, other_moves), strict=True
    ):
        data["packed"] = packed_tensor(moves)
        for name in ("packed", "local", "last", "z"):
            output[name] = predict(states[name], data.pop(name))
        output["decoder"] = d
    blocks = np.array(panel["blocks"])[keep]
    initial = market.get(addresses[0], "development")["time"]
    summary = assess(truth, direct, wrong, blocks, max(raw_error, other_error))
    if any(
        summary["stages"]["decoder"]["correct"][key] != 0
        for key in ("hit_peak", "hit_valley")
    ):
        raise ValueError("Historical decoder score differs from 0/16416")
    rows = np.stack([market.get(a, "development") for a in addresses])
    arrays = {
        "panel_row": np.flatnonzero(keep),
        "addresses": np.asarray(addresses),
        "donors": np.asarray(donors),
        "block": blocks,
        "contract": np.array([market.runs[a[0]][1] for a in addresses]),
        "product": np.array([market.runs[a[0]][0] for a in addresses]),
        "time": rows["time"][:, LO + 1 : HI - 1],
        "truth": truth,
        "donor_truth": primary(other_moves),
        "lag": np.arange(256, 64, -1),
        **{name: direct[name] for name in direct},
        **{"wrong_" + name: wrong[name] for name in wrong},
    }
    if replay_only:
        with np.load(folder / "paired.npz", allow_pickle=False) as stored:
            if arrays.keys() != set(stored.files):
                raise ValueError("Replay array inventory mismatch")
            for name, array in arrays.items():
                if array.dtype.kind == "f":
                    np.testing.assert_allclose(
                        array, stored[name], rtol=1e-8, atol=1e-8
                    )
                else:
                    np.testing.assert_array_equal(array, stored[name])
        original = json.loads((folder / "scores.json").read_text())
        if (
            summary["verdict"] != original["verdict"]
            or summary["transitions"] != original["transitions"]
        ):
            raise ValueError("Restored decision differs")
        return {
            "original_price_max_error_bp": replay_errors,
            "all_windows": len(addresses),
            "all_readouts_and_controls_replayed": True,
        }
    j = 256 - 200
    fields = {
        "truth": truth,
        **{k: direct[k] for k in STAGES},
        **{"wrong_" + k: wrong[k] for k in STAGES},
    }
    sample = {
        "contract": arrays["contract"][0].item(),
        "shanghai": str(np.datetime64(int(initial[311]), "m")),
        "position_1based": 312,
        "lag": 200,
        "two_legs_log_bp": {k: v[0, j : j + 2].tolist() for k, v in fields.items()},
        "class": {k: int(turns(v)[0][0, j]) for k, v in fields.items()},
    }
    if (
        sample["contract"] != "DCE.v202401"
        or sample["shanghai"] != "2023-12-13T14:27"
        or sample["class"]["truth"] != 1
    ):
        raise ValueError("Prespecified example moved")
    summary.update(
        seed=seed,
        example=sample,
        original_price_max_error_bp=replay_errors,
        fit_input_oracle_max_error_log_bp=fit_error,
        readout_fit={
            name: {
                "training_mae_log_bp": float(state["fit_mae"].mean()),
                "training_zero_mae_log_bp": float(state["zero_mae"].mean()),
                "normal_equation_relative_residual_max": float(
                    state["relative_stationarity"].max()
                ),
                "coefficients": state["coeff"].numel(),
            }
            for name, state in states.items()
        },
    )
    with atomic(folder / "paired.npz") as tmp, tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    save_json(folder / "scores.json", summary)
    members = {k: sha(folder / k) for k in ("paired.npz", "readouts.pt", "scores.json")}
    save_json(
        folder / "complete.json",
        {"identity": identity, "seed": seed, "members": members},
    )
    print(f"Seed {seed}: {summary['verdict']}", flush=True)
