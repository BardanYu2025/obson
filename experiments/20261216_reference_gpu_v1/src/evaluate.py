"""Development at the terminal step only. Fixed seed-zero and arithmetic controls."""

from collections import defaultdict
import time
import numpy as np
import torch
from .score import (
    subjects,
    panel_cert,
    fit_readers,
    predict,
    bootstrap,
    verdict,
    direction,
)
from .history import errors, summarize, read_state, baseline
from .train import tensors, Pair, ARMS
from .data import chunks, offset_array
from .identity import CFG, atomic, save, sha


def archive(f, values):
    with atomic(f) as path:
        with path.open("wb") as stream:
            np.savez_compressed(stream, **values)
    return sha(f)


def certify(panel, bars):
    result = {}
    for (part, p), seq in panel.items():
        data = subjects(seq, bars)
        result[part + str(p)] = panel_cert(data, part, p)
    return result


@torch.inference_mode()
def memory(models, bars, seq, device):
    code = defaultdict(list)
    costs = defaultdict(float)
    history = {k: defaultdict(list) for k in [*models, "plain_half"]}
    gallery = {}
    ix = offset_array(seq)
    for q, observations in chunks(bars, ix):
        x, t, _ = tensors(observations, device)
        for name, model in models.items():
            if name not in gallery:
                flat_h, _, flat_f, flat_p = read_state(
                    model.eval(), torch.zeros_like(t[:2]), torch.zeros_like(x[:2])
                )
                if any(torch.count_nonzero(v).item() for v in (flat_h, flat_f, flat_p)):
                    raise ValueError("flat price changed")
            before = time.monotonic()
            h, u, f, p = read_state(model.eval(), t, x)
            old, now = (
                u.cpu().numpy().reshape(len(u), 256).copy().reshape(2, len(q), 256)
            )
            costs[name] += time.monotonic() - before
            code[name].append(now)
            code[name + "_delta"].append(now.astype(float) - old.astype(float))
            for key, a in errors(
                q, observations[1], p.cpu().numpy(), f.cpu().numpy()
            ).items():
                history[name][key].append(a)
            if name not in gallery:
                gallery[name] = p[len(q) : len(q) + 4].cpu().numpy()
                gallery[name + "_h"] = h[len(q) : len(q) + 4].cpu().numpy()
        f, p = baseline(t)
        for key, a in errors(
            q, observations[1], p.cpu().numpy(), f.cpu().numpy()
        ).items():
            history["plain_half"][key].append(a)
        if "quotes" not in gallery:
            gallery["quotes"] = q[:4].copy()
            gallery["plain_half"] = p[len(q) : len(q) + 4].cpu().numpy()
    hrows = {
        k: {field: np.concatenate(v) for field, v in d.items()}
        for k, d in history.items()
    }
    states = {k: np.concatenate(v) for k, v in code.items()}
    return (
        states,
        hrows,
        gallery,
        {k: v * 1000 / (2 * len(seq)) for k, v in costs.items()},
    )


def get_panel(models, bars, seq, device, part, p, expected):
    d = subjects(seq, bars)
    if panel_cert(d, part, p) != expected[part + str(p)]:
        raise ValueError("panel changed")
    codes, rows, gallery, latency = memory(models, bars, seq, device)
    d.update(codes)
    return d, rows, gallery, latency


def evaluate(pair, bars, panel, plan, folder, review):
    seed = pair.seed
    if pair.step != CFG["updates"]:
        raise ValueError("terminal only")
    zero = Pair(seed, pair.device)
    if zero.initial != pair.initial:
        raise ValueError("zero-step control")
    models = dict(zip(ARMS, pair.models, strict=True))
    models.update({k + "_zero": m for k, m in zip(ARMS, zero.models, strict=True)})
    methods = [*models, "price", "dedicated"]
    print(seed, "fitting fresh readers on 1-minute calibration only", flush=True)
    bank, _, _, _ = get_panel(
        models,
        bars,
        panel["calibration", 1],
        pair.device,
        "calibration",
        1,
        plan["frames"],
    )
    readers = fit_readers(bank, methods)
    reader_hash = archive(folder / "readers.npz", readers)
    report = {
        "seed": seed,
        "readers": reader_hash,
        "initial": pair.initial,
        "calibration": len(bank["y"]),
        "periods": {},
        "audit": pair.audit,
        "elapsed": pair.elapsed,
    }
    archive(
        review / f"calibration-{seed}.npz",
        dict(**bank, **{"reader_" + k: v for k, v in readers.items()}),
    )
    for p in CFG["periods"]:
        seq = panel["development", p]
        print(
            seed,
            "scoring development",
            p,
            "minutes",
            len(seq),
            "paired windows",
            flush=True,
        )
        d, rows, gallery, timing = get_panel(
            models, bars, seq, pair.device, "development", p, plan["frames"]
        )
        metrics, cols = predict(readers, d, methods)
        prices = {k: summarize(v, p, d["product"]) for k, v in rows.items()}
        info = dict(
            metrics=metrics,
            prices=prices,
            ms_per_window_with_checks=timing,
            flat_and_shared_rows_verified=True,
        )
        if p == 1:
            intervals = bootstrap(d["y"], d["block"], cols)
            info["intervals"] = intervals
            info["decision"] = verdict(
                metrics, intervals, all(prices[k]["passed"] for k in ARMS)
            )
        for k in models:
            metrics[k]["shuffled_direction"] = direction(
                d["y"], np.roll(cols[k + "_pred"], len(seq) // 2)
            )
        arrays = {**d, **cols}
        arrays.update({f"h_{m}_{k}": v for m, r in rows.items() for k, v in r.items()})
        info["rows_sha256"] = archive(review / f"rows-{seed}-{p}.npz", arrays)
        info["examples_sha256"] = archive(review / f"gallery-{seed}-{p}.npz", gallery)
        report["periods"][str(p)] = info
    archive(review / f"train-{seed}.npz", {"terms": np.asarray(pair.history)})
    save(review / f"score-{seed}.json", report)
    return report


def decide(reports):
    if set(reports) != set(CFG["seeds"]):
        raise ValueError("both seeds required")
    decisions = [r["periods"]["1"]["decision"] for r in reports.values()]
    ok = all(v["passed"] for v in decisions)
    extended = all(v["exceeds_specific"] for v in decisions)
    return dict(
        primary_pass=ok,
        hard_and_specialist=extended,
        scope=(
            "development_transfer_and_hard_pairs"
            if extended
            else "related_duration_transfer_only"
            if ok
            else "stop_recipe"
        ),
        final_holdout_opened=False,
        seeds={str(k): r["periods"]["1"]["decision"] for k, r in reports.items()},
    )
