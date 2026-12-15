"""Physical development from the training decoder."""

import json

import numpy as np
import torch

from .baseline import dct_fields
from .common import BLOCK_DAYS, DESIGN, ROOT, atomic, save_json
from .data import AGES
from .diagnostics import question_checks
from .gallery import gallery
from .inference import decode, reconstruct
from .prices import quotes, targets
from .score import NAMES, decision, metrics, score, wick_lengths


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


def evaluate(market, net, device, dest):
    split = "development"
    dest.mkdir(parents=True, exist_ok=True)
    fixed = json.loads((ROOT / "configs/panels.json").read_text())
    if fixed["catalog"] != market.receipt:
        raise ValueError("Panel addresses belong to a different cache")
    out = {}
    net.eval()
    for per in DESIGN["periods"]:
        key = str(per)
        panel = fixed[split].get(key)
        if panel is None:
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
        # Serialize only the last 256 numbers before asking for all 512 bars.
        single = decode(net.decoder, embedding[:, -1].copy(), anchor, device)
        # Same 16 KiB as the learned state, no neural model or compression.
        if embedding[0].nbytes != actual[0].astype("f8").nbytes:
            raise ValueError("Byte budget changed")
        predictions = {"state": decoded, "raw_fp64": actual.astype("f8")}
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
        wrong = np.full_like(actual, np.nan)
        if len(donor_index):
            other, donor_states = reconstruct(
                net,
                market,
                [donors[j] for j in donor_index],
                anchor[donor_index],
                device,
                return_states=True,
            )
            predictions["shuffle"][donor_index] = other
            wrong[donor_index] = decode(
                net.decoder, donor_states[:, -1].copy(), anchor[donor_index], device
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
            cell = decision(scores, blocks, inside, np.where(valid, 1, -1), j)
            bands[label] = cell
        entry = {
            "windows": len(rows),
            "paired_windows": int(inside.sum()),
            "qa_diagnostic": question_checks(net, market, rows, per, embedding, device),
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
            gallery(dest / f"single-gallery-{per}.svg", actual, single, products, per)
            with atomic(dest / f"prices-{per}.npz") as tmp, tmp.open("wb") as stream:
                np.savez_compressed(
                    stream,
                    true=actual,
                    single=single,
                    single_wrong=wrong,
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
