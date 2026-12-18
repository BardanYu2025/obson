"""Frozen measurements. Each training snapshot is reconstructed after BOTH fits."""

import numpy as np

from .address import turn_source
from .challenge import EDGES, edge_scores, excess, neighbours
from .identity import CFG, check, read, save, sha
from .order import compare, halves, order_scores
from .questions import ORIGINAL, TURN, contrast, direction, event, fields, rv
from .readout import (
    coefficients,
    direct,
    encode,
    indices,
    learned,
    read_events,
    structure,
    turn_values,
)
from .scoring import summary, turn_report
from .statistics import balanced, cells, dates, fscore
from .train import ARMS, fingerprint

EXTRA = (
    "within_local",
    "within_full",
    "fresh_turn",
    "fresh_false",
    "leaving_turn",
    "leaving_false",
)
PRIMARY = (
    "local",
    "full",
    "far",
    "profile",
    "structure_far",
    "structure_profile",
    "turn",
    "false",
)


def compact(rec):
    """The endpoints use the actual original report, including its calendar weights."""
    direct_rec = rec["direct"]
    order = rec["order"]
    turn = direct_rec["turn"]
    entries = {
        "local": order["local"],
        "full": order["full"],
        "synchronous": order["synchronous"],
        "far": direct_rec["far"],
        "profile": direct_rec["profile"],
        "structure_far": rec["structure"]["far"],
        "structure_profile": rec["structure"]["profile"],
        "turn": turn,
        "single_turn": turn["single"],
        **{
            k: turn[k]
            for k in ("missed", "reversed", "false", "flat", "one_flat", "same_sign")
        },
    }
    entries.update({k: rec["challenge"][k] for k in ("within_local", "within_full")})
    for key, _, _ in EDGES:
        for name in ("turn", "false"):
            entries[key + "_" + name] = rec["edges"][key][name]
    stats = {k: v["score"] for k, v in entries.items()}
    stats.update({k: v["score"] for k, v in rec["challenge"].items()})
    for edge, _, _ in EDGES:
        for k in ("turn", "false", "flips"):
            stats[edge + "_" + k] = rec["edges"][edge][k]["score"]
    # Count all valid questions across the three bands. They can overlap,
    # so use these for coverage over time, never for independent sample counts.
    for reader in ("direct", "structure"):
        for group in ("regions", "range_bands"):
            parts = rec[reader][group]
            total = sum(x["n"] for x in parts.values())
            stats[f"{reader}_{group}"] = (
                sum(x["hits"] for x in parts.values()) / total if total else None
            )
            for segment, x in parts.items():
                stats[f"{reader}_{group}_{segment}"] = x["score"]
    stats.update(
        ohlc_bp=float(np.mean(direct_rec["price"]["ohlc_log_bp_mae"])),
        **{"wrong_day_" + k: order[k]["wrong_date"] for k in ("local", "full")},
    )
    return dict(
        values=stats,
        influence={k: entries[k]["influence"] for k in (*PRIMARY, *EXTRA)},
        denominators=dict(
            pairs=order["local"]["parents"],
            within=rec["challenge"]["within_local"]["parents"],
            clock=rec["challenge"]["clock_local"]["parents"],
            fresh=rec["edges"]["fresh"]["centers"],
            leaving=rec["edges"]["leaving"]["centers"],
            nonturn=turn["false"]["n"],
            turning=turn["missed"]["n"],
            far=direct_rec["far"]["n"],
            profile=direct_rec["profile"]["n"],
        ),
    )


def intermediate(net, bars, p, truth):
    # Identical prices, fixed-basis order, re-fit calibration and all shifts.
    # No substitution, synthetic pairs or other final-only controls are needed here.
    main, probe, _, views, _ = learned(net, bars, p)
    direct_rec = summary(main, truth, p)
    packed = turn_values(bars, p, lambda x, ix: read_events(net, x, ix), True)
    uv = packed[:, :, :7]
    direct_rec["turn"] = turn_report(uv, truth, p, dates(p))
    scores = dict(
        challenge=excess(views, p)[0],
        edges=edge_scores(packed[:, :, 7:], truth["edge"], p),
        direct=direct_rec,
        structure=summary(probe, truth, p),
        order=order_scores(views, p)[0],
    )
    return compact(scores)


def training_point(net, bars, p):
    # Paired train histories cover 513 minutes: two shifts, not 64.
    # They are not used to choose or fit a new head.
    rows = p["fit"]
    days = np.unique(rows[:, 3])
    q, w, b = coefficients(net)
    views = {}
    for side in (0, 1):
        x = fields(bars, p, rows, side)
        for parity in (0, 1, None):
            z = encode(net, x, parity)
            at = structure(z, q)
            views[side, parity] = halves(at, parity)
            if side == 0 and parity is None:
                current = z
                goal = x
                output = direct(z, at, w, b)
    scores = {}
    for name, pairs in (("local", [(0, 1), (1, 0)]), ("full", [(None, None)])):
        scores[name] = float(
            np.mean([compare(views[0, i], views[1, j]) for i, j in pairs])
        )
    train_panel = {k: rows for k in ("opposite", "single", "turn", "pairs")}
    numbered = {(s, (2 if m is None else m)): v for (s, m), v in views.items()}
    residuals, _ = excess(numbered, train_panel, within_only=True)
    for k in ("within_local", "within_full"):
        scores[k] = residuals[k]["score"] if k in residuals else None
    pred_r, gap, up, lo = output.transpose(2, 0, 1)
    r, v = rv(goal)
    for name, y, guess in [
        ("far", direction(r)[:, :225], direction(pred_r)[:, :225]),
        ("profile", contrast(v), contrast(abs(pred_r - gap) + up + lo)),
    ]:
        scores[name] = balanced(y, guess == y, rows, days, p["names"], ORIGINAL[name])[
            "score"
        ]
    before = encode(net, fields(bars, p, rows, offset=0))
    y, _ = turn_source(bars, rows)
    a, after = [
        event(indices(z[:, :512], np.tile(TURN - shift, (len(rows), 1))))
        for shift, z in enumerate([before, current])
    ]
    scores["turn"] = fscore(cells(y, a[:, None, :], after[:, None, :]), rows, days)[
        "score"
    ]
    negatives = y == 0
    scores["false"] = (
        float(np.mean(np.stack([a[negatives], after[negatives]]) != 0))
        if negatives.any()
        else None
    )
    scores["mae"] = float(abs(pred_r - r).mean())
    return scores


def verify_points(t):
    if t.i != CFG["steps"] or list(t.snapshots) != CFG["marks"]:
        raise ValueError("incomplete curve snapshots")
    for arm in ARMS:
        if t.snapshots[0][arm]["sha"] != t.init or t.snapshots[t.i][arm][
            "sha"
        ] != fingerprint(t.models[arm]):
            raise ValueError("curve endpoint drift")
    for step in CFG["marks"]:
        if set(t.snapshots[step]) != set(ARMS):
            raise ValueError("curve arm missing")


def measure(t, bars, p, truth, reports, folder, token):
    verify_points(t)
    cache = folder / f"progress-{t.seed}"
    cache.mkdir(exist_ok=True)
    points = []
    den = compact(reports["zero"])["denominators"]
    for step in CFG["marks"]:
        print(f"Frozen curves seed {t.seed} step {step}/{t.i}", flush=True)
        row = dict(step=step, epoch=step // CFG["per_epoch"], arms={})
        for arm in ARMS:
            net = t.replay_point(step, arm)
            fit = training_point(net, bars, p)
            if step == 0:
                dev = compact(reports["zero"])
            elif step == t.i:
                dev = compact(reports[arm])
            else:
                saved = cache / f"{step}-{arm}.json"
                receipt = saved.with_suffix(".receipt")
                identity = dict(
                    plan=token,
                    step=step,
                    seed=t.seed,
                    arm=arm,
                    weights=t.snapshots[step][arm]["sha"],
                )
                if receipt.exists():
                    check(saved, read(receipt))
                    prior = read(saved)
                    if prior["identity"] != identity or prior["train"] != fit:
                        raise ValueError("wrong intermediate evaluation")
                    dev = prior["development"]
                else:
                    dev = intermediate(net, bars, p, truth)
                    save(saved, dict(identity=identity, train=fit, development=dev))
                    save(receipt, dict(sha256=sha(saved), bytes=saved.stat().st_size))
            if dev["denominators"] != den:
                raise ValueError("curve denominator drift")
            entry = dict(train=fit, development=dev, sha=t.snapshots[step][arm]["sha"])
            if step:
                losses = np.asarray(
                    [r[arm][:8] for r in t.trace[step - CFG["per_epoch"] : step]]
                )
                entry["last_epoch_losses"] = dict(
                    zip(CFG["tasks"], losses.mean(0).tolist(), strict=True)
                )
            if step == 0 and row["arms"] and entry != row["arms"]["prior"]:
                raise ValueError("unequal zero points")
            if fingerprint(net) != entry["sha"]:
                raise ValueError("measurement changed snapshot")
            row["arms"][arm] = entry
        points.append(row)
    result = dict(
        seed=t.seed,
        points=points,
        selection="last_only",
        days=dates(p).tolist(),
        training_pairs=len(p["fit"]),
        training_within=int((neighbours(p["fit"]) >= 0).sum()),
        training_shifts=2,
        development_shifts=64,
    )
    save(folder / f"curve-{t.seed}.json", result)
    return result
