"""Blind scoring entry. Raw prices are supplied only to metrics and calibration targets."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .common import BLOCK_DAYS, DESIGN, EVALUATION, atomic, save_json
from .data import AGES, batch
from .readout import QuoteReader, fit_reader, predict, representations
from .score import NAMES, decision, metrics, score, wick_lengths
from .gallery import gallery
from .loss import field_losses, pair_losses


@torch.no_grad()
def latent_diagnostics(market, model, device):
    result = {}
    for per in DESIGN["periods"]:
        if ("development", per, 513) not in market.tables:
            continue
        addresses = market.draw(
            "development", per, 513, 16, np.random.default_rng([391, per])
        )
        totals = []
        auxiliary = []
        for i in range(0, len(addresses), 2):
            tensors = batch(market, addresses[i : i + 2], True, device)
            fields = []
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                z = model.encoder(tensors["x"])
                field_losses(model, z, tensors, fields)
                auxiliary.append(
                    torch.stack(pair_losses(model, z, tensors)).float().cpu()
                )
            totals.append(torch.stack(fields).float().cpu())
        result[str(per)] = {
            "source_pairs": len(addresses),
            "field_by_age_sums": torch.stack(totals).sum(0).tolist(),
            "delta_and_geometry_loss": torch.stack(auxiliary).mean(0).tolist(),
        }
    return {
        "columns": [
            "eligible",
            "equivalent_hits",
            "uniform_expected_hits",
            "unique_questions",
            "unique_hits",
        ],
        "use": "development diagnostics only",
        "periods": result,
    }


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


def support(market):
    report = {}
    for split in ("calibration", "development", "final"):
        report[split] = {}
        for per in DESIGN["periods"]:
            cap = (
                DESIGN["calibration_per_period"]
                if split == "calibration"
                else DESIGN["panel_per_period"]
            )
            panel = market.panel(split, per, cap)
            entry = {"windows": len(panel)}
            if panel and split != "calibration":
                match = matched_windows(market, panel)
                blocks, inside = paired_coordinates(market, panel, match)
                valid = inside & np.array([a is not None for a in match])
                entry.update(
                    matched_inside=int(valid.sum()), blocks=len(set(blocks[valid]))
                )
            report[split][str(per)] = entry
    return report


def training_wicks(market, period):
    panel = market.panel("train", period, 256)
    if not panel:
        return [0.0, 0.0]
    values = np.concatenate([market.get(a, 512)["value"][:, :4] for a in panel])
    u, low = wick_lengths(values)
    return [float(np.median(u)), float(np.median(low))]


def calibrate(market, encoder, device, seed):
    panel = []
    for per in DESIGN["periods"]:
        panel += market.panel("calibration", per, DESIGN["calibration_per_period"])
    if not panel:
        raise ValueError("No independent reader calibration windows")
    z, truth = representations(market, panel, encoder, device)
    periods = np.array([market.runs[i][2] for i, _ in panel])
    readers = {}
    for k, v in z.items():
        print(
            f"Seed {seed}: calibrating frozen {k} reader on {len(panel)} windows",
            flush=True,
        )
        readers[k] = fit_reader(v, truth, periods, device, seed)
    return readers


def read_modules(states, device):
    readers = {}
    for k, weights in states.items():
        readers[k] = QuoteReader().to(device).eval()
        readers[k].load_state_dict(weights)
    return readers


def evaluate(market, encoder, readers, device, dest, split, allowed=None):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    out = {}
    encoder.eval()
    for per in DESIGN["periods"]:
        panel = market.panel(split, per, DESIGN["panel_per_period"])
        if not panel or (allowed is not None and str(per) not in allowed):
            out[str(per)] = {
                "status": "no_panel" if not panel else "outside_development_scope"
            }
            continue
        print(f"Scoring {split}, {per}-minute, {len(panel)} full windows", flush=True)
        z, truth = representations(market, panel, encoder, device)
        actual = truth.numpy()
        anchor = truth[:, 0, 0]
        predictions = {k: predict(readers[k], z[k], anchor, device) for k in z}
        match = matched_windows(market, panel)
        available = np.array([a is not None for a in match])
        predictions["shuffle"] = predictions["state"].copy()
        predictions["replaced_activity"] = predictions["state"].copy()
        keep = np.flatnonzero(available)
        for start in range(0, len(keep), 8):
            ix = keep[start : start + 8]
            src = batch(market, [match[j] for j in ix], False, device)["x"]
            x = batch(market, [panel[j] for j in ix], False, device)["x"]
            x[:, :, [4, 5, 6, 8, 9, 10]] = src[:, :, [4, 5, 6, 8, 9, 10]]
            with torch.no_grad():
                for k, input_x in (("shuffle", src), ("replaced_activity", x)):
                    with torch.autocast(
                        device_type=device.type,
                        dtype=torch.bfloat16,
                        enabled=device.type == "cuda",
                    ):
                        zz = encoder(input_x).float().cpu()
                    predictions[k][ix] = predict(
                        readers["state"], zz, anchor[ix], device
                    )
        typical = training_wicks(market, per)
        for name, widths in (("zero_wicks", [0, 0]), ("typical_wicks", typical)):
            y = predictions["state"].copy()
            op, cl = y[:, :, 0], y[:, :, 3]
            y[:, :, 1] = np.maximum(op, cl) + op * widths[0] * 1e-4
            y[:, :, 2] = np.minimum(op, cl) - op * widths[1] * 1e-4
            predictions[name] = y
        scores = {
            k: np.stack([score(t, y) for t, y in zip(actual, pred)])
            for k, pred in predictions.items()
        }
        for k in ("shuffle", "replaced_activity"):
            scores[k][~available] = 0
        blocks, inside = paired_coordinates(market, panel, match)
        eligible = np.where(available, 1, -1)
        bands = {}
        for j, (lo, hi) in enumerate(AGES):
            label = f"{lo}-{hi}"
            if allowed is not None and label not in allowed[str(per)]:
                continue
            cell = decision(scores, blocks, inside, eligible, j)
            cell["overall"] = {k: metrics(v[:, j].sum(0)) for k, v in scores.items()}
            bands[label] = cell
        products = np.array([market.runs[i][0] for i, _ in panel])
        by_product = {
            str(k): [metrics(v) for v in scores["state"][products == k].sum(0)]
            for k in sorted(set(products))
        }
        gallery(
            dest / f"gallery-{per}.svg", actual, predictions["state"], products, per
        )
        file = dest / f"prices-{per}.npz"
        with atomic(file) as tmp, tmp.open("wb") as stream:
            np.savez_compressed(
                stream,
                true=actual,
                **predictions,
                addresses=panel,
                match=np.asarray([a or (-1, -1) for a in match]),
                time=np.stack([market.get(a, 512)["time"] for a in panel]),
                market_block=blocks,
                product=products,
                matched=available,
                whole_block=inside,
                score_names=NAMES,
                turn_deadband_log_bp=EVALUATION["turn_deadband_log_bp"],
            )
        out[str(per)] = {
            "status": "scored",
            "windows": len(panel),
            "matched": int(available.sum()),
            "bands": bands,
            "by_product": by_product,
            "typical_wicks_bp": typical,
            "historical_tick_scope": "unverified; all-scope scores in basis points",
            "turn_deadband_log_bp": EVALUATION["turn_deadband_log_bp"],
            "turn_protocol": EVALUATION["turn_protocol"],
        }
    save_json(dest / "metrics.json", out)
    return out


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
                    if all(x[k] for x in cells):
                        tags.append(k)
                if tags:
                    names[band] = tags
        if names:
            chosen[p] = names
    return chosen
