"""Physical development and confirmation from the training decoder."""

from collections import defaultdict
import json

import numpy as np
import torch

from .common import BLOCK_DAYS, DESIGN, ROOT, atomic, save_json
from .data import AGES
from .prices import quotes, targets
from .baseline import dct_fields
from .inference import reconstruct
from .score import NAMES, decision, metrics, score, wick_lengths
from .gallery import gallery


def eligible_final(market, addr):
    run = market.runs[addr[0]]
    cutoff = np.datetime64(DESIGN["legacy_unseen_after"], "m").astype(int)
    return (
        run[3] != "final"
        or run[0] in DESIGN["held_products"]
        or market.get(addr, 512)["time"][0] >= cutoff
    )


def matched_windows(market, panel):
    by_contract = defaultdict(list)
    used = {tuple(market.runs[i][1:4]) for i, _ in panel}
    for i, (_, contract, period, split, _, n) in enumerate(market.runs):
        key = (contract, period, split)
        if key not in used:
            continue
        for off in sorted(set(range(0, n - 511, 512)) | {n - 512}):
            addr = (i, off)
            if eligible_final(market, addr):
                bars = market.get(addr, 512)
                vol = bars["value"][:, 4]
                activity = (
                    float(np.log1p(vol[np.isfinite(vol)]).mean())
                    if np.isfinite(vol).any()
                    else 0.0
                )
                by_contract[key].append(
                    (int(bars["time"][0]), int(bars["time"][-1]), activity, addr)
                )
    result = []
    for addr in panel:
        bars = market.get(addr, 512)
        vol = bars["value"][:, 4]
        level = (
            float(np.log1p(vol[np.isfinite(vol)]).mean())
            if np.isfinite(vol).any()
            else 0.0
        )
        key = tuple(market.runs[addr[0]][1:4])
        size = 1440 * BLOCK_DAYS[str(key[1])]
        block = int(bars["time"][-1]) // size
        candidates = [
            (not (lo // size == hi // size == block), abs(v - level), a)
            for lo, hi, v, a in by_contract[key]
            if hi < bars["time"][0] or lo > bars["time"][-1]
        ]
        result.append(min(candidates)[2] if candidates else None)
    return result


def coordinates(market, panel):
    starts = np.array([int(market.get(a, 512)["time"][0]) for a in panel])
    ends = np.array([int(market.get(a, 512)["time"][-1]) for a in panel])
    size = 1440 * BLOCK_DAYS[str(market.runs[panel[0][0]][2])]
    return ends // size, (starts // size) == (ends // size)


def paired_coordinates(market, panel, matched):
    blocks, inside = coordinates(market, panel)
    size = 1440 * BLOCK_DAYS[str(market.runs[panel[0][0]][2])]
    for i, addr in enumerate(matched):
        if addr is None:
            inside[i] = False
        else:
            time = market.get(addr, 512)["time"]
            inside[i] &= int(time[0]) // size == int(time[-1]) // size == blocks[i]
    return blocks, inside


def training_wicks(market, period):
    panel = market.panel("train", period, 256)
    if not panel:
        return [0.0, 0.0]
    values = np.concatenate([market.get(a, 512)["value"][:, :4] for a in panel])
    u, low = wick_lengths(values)
    return [float(np.median(u)), float(np.median(low))]


def shared_scope(results):
    # Per capability, require both seeds AND protection of the oldest distance for broad memory claims.
    chosen = {}
    for p in map(str, DESIGN["periods"]):
        levels = [r.get(p, {}).get("bands", {}) for r in results]
        names = {}
        for band in levels[0].keys() if levels else []:
            cells = [x.get(band, {}) for x in levels]
            if all(x.get("status") == "scored" for x in cells):
                tags = []
                for k in ("price", "wicks", "turn"):
                    if all(x.get(k, False) for x in cells):
                        tags.append(k)
                if tags:
                    names[band] = tags
        if names:
            chosen[p] = names
    return chosen


def confirmation_cell(result, allowed):
    # Only report capabilities and distance bands nominated before the final panel opened.
    cell = {k: result[k] for k in ("market_blocks", "matched_windows", "status")}
    if cell["status"] != "scored":
        return cell
    for tag in allowed:
        cell[tag] = result[tag]
    m = result["metrics"]
    needed = set()
    if "price" in allowed:
        cell["comparisons"] = result["comparisons"]
        needed.update(
            (
                "four_hit_rate",
                "open_mae_bp",
                "high_mae_bp",
                "low_mae_bp",
                "close_mae_bp",
            )
        )
    if "wicks" in allowed:
        needed.update(
            (
                "upper_mae_bp",
                "lower_mae_bp",
                "upper_long_miss_rate",
                "lower_long_miss_rate",
            )
        )
    if "turn" in allowed:
        cell["turn_available"] = result["turn_available"]
        needed.update(
            (
                "peak",
                "valley",
                "called_peak",
                "called_valley",
                "hit_peak",
                "hit_valley",
                "peak_recall",
                "valley_recall",
                "peak_precision",
                "valley_precision",
                "flat_false_rate",
                "trend_false_rate",
            )
        )
    cell["metrics"] = {k: m[k] for k in sorted(needed)}
    return cell


def evaluate(market, net, device, dest, split, allowed=None):
    dest.mkdir(parents=True, exist_ok=True)
    fixed = json.loads((ROOT / "configs/panels.json").read_text())
    if fixed["catalog"] != market.receipt:
        raise ValueError("Panel addresses belong to a different cache")
    out = {}
    net.eval()
    for per in DESIGN["periods"]:
        key = str(per)
        panel = fixed[split].get(key)
        if panel is None or (allowed is not None and key not in allowed):
            out[key] = {
                "status": "no_panel" if panel is None else "outside_development_scope"
            }
            continue
        rows, donors = panel["addresses"], panel["donors"]
        blocks, inside = paired_coordinates(market, rows, donors)
        if not (
            np.array_equal(blocks, panel["blocks"])
            and np.array_equal(inside, panel["inside"])
        ):
            raise ValueError("Frozen market-block assignment changed")
        print(f"Scoring {split} {per} min, {len(rows)} windows", flush=True)
        actual = np.stack([market.get(a, 512)["value"][:, :4] for a in rows])
        anchor = actual[:, 0, 0]
        decoded, embedding = reconstruct(
            net, market, rows, anchor, device, return_states=True
        )
        predictions = {"state": decoded}
        _, approx = dct_fields(targets(actual))
        predictions["dct"] = quotes(
            torch.from_numpy(approx), torch.from_numpy(anchor)
        ).numpy()
        predictions["flat"] = np.broadcast_to(anchor[:, None, None], actual.shape)
        donor_index = np.array(
            [j for j, a in enumerate(donors) if a is not None], dtype=int
        )
        # Undefined donor rows never enter any comparison or gain denominator.
        predictions["shuffle"] = np.full_like(actual, np.nan)
        if len(donor_index):
            predictions["shuffle"][donor_index] = reconstruct(
                net,
                market,
                [donors[j] for j in donor_index],
                anchor[donor_index],
                device,
            )
        typical = training_wicks(market, per)
        for name, widths in (("zero_wicks", [0.0, 0.0]), ("typical_wicks", typical)):
            y = predictions["state"].copy()
            op, cl = y[..., 0], y[..., 3]
            y[..., 1] = np.maximum(op, cl) + op * widths[0] * 1e-4
            y[..., 2] = np.minimum(op, cl) - op * widths[1] * 1e-4
            predictions[name] = y
        valid = np.array([a is not None for a in donors])
        scores = {}
        for name, pred in predictions.items():
            use = valid if name == "shuffle" else np.ones(len(rows), bool)
            if not np.isfinite(pred[use]).all() or (pred[use] <= 0).any():
                raise ValueError(
                    f"Non-finite or non-positive reconstructed quote: {name}"
                )
            cube = np.zeros((len(rows), len(AGES), len(NAMES)))
            for j in np.flatnonzero(use):
                cube[j] = score(actual[j], pred[j])
            scores[name] = cube
        bands = {}
        for j, (lo, hi) in enumerate(AGES):
            label = f"{lo}-{hi}"
            if allowed is not None and label not in allowed[key]:
                continue
            cell = decision(scores, blocks, inside, np.where(valid, 1, -1), j)
            bands[label] = (
                cell
                if allowed is None
                else confirmation_cell(cell, allowed[key][label])
            )
        entry = {
            "windows": len(rows),
            "paired_windows": int(inside.sum()),
            "bands": bands,
        }
        if split == "development":
            entry["whole_window_paired"] = {
                k: metrics(cube[inside].sum((0, 1))) for k, cube in scores.items()
            }
            products = np.asarray([market.runs[i][0] for i, _ in rows])
            entry["typical_wicks_bp"] = typical
            entry["paired_by_product"] = {
                str(k): [
                    metrics(v) for v in scores["state"][inside & (products == k)].sum(0)
                ]
                for k in np.unique(products[inside])
            }
            for j, (lo, hi) in enumerate(AGES):
                bands[f"{lo}-{hi}"]["paired_baselines"] = {
                    k: metrics(cube[inside, j].sum(0)) for k, cube in scores.items()
                }
            gallery(
                dest / f"gallery-{per}.svg", actual, predictions["state"], products, per
            )
            with atomic(dest / f"prices-{per}.npz") as tmp, tmp.open("wb") as stream:
                np.savez_compressed(
                    stream,
                    true=actual,
                    embedding=embedding,
                    prediction=predictions["state"],
                    dct=predictions["dct"],
                    shuffle=predictions["shuffle"],
                    addresses=rows,
                    match=np.asarray([a or [-1, -1] for a in donors]),
                    product=products,
                    contract=np.asarray([market.runs[i][1] for i, _ in rows]),
                    time=np.stack([market.get(a, 512)["time"] for a in rows]),
                    market_block=blocks,
                    whole_block=inside,
                )
        out[key] = entry
    save_json(dest / "metrics.json", out)
    return out


def primary_verdict(results):
    cells = [r.get("1", {}).get("bands", {}).get("65-256", {}) for r in results]
    if len(cells) != 2 or any(
        c.get("status") != "scored" or not c.get("turn_available") for c in cells
    ):
        return {"status": "insufficient_support"}
    passed = {cap: all(c[cap] for c in cells) for cap in ("price", "wicks", "turn")}
    return {
        "status": (
            "joint_price_and_turn_pass"
            if passed["price"] and passed["turn"]
            else "joint_gate_not_met"
        ),
        **passed,
        "by_seed": {
            str(s): {cap: c[cap] for cap in passed}
            for s, c in zip(DESIGN["seeds"], cells)
        },
    }


def full_ranges(scope):
    # The newest bar is an endpoint: a strictly interior peak/valley cannot be assigned there.
    all_bands = [f"{lo}-{hi}" for lo, hi in AGES]
    return {
        per: {
            cap: all(
                cap in bands.get(k, [])
                for k in (all_bands[1:] if cap == "turn" else all_bands)
            )
            for cap in ("price", "wicks", "turn")
        }
        for per, bands in scope.items()
    }
