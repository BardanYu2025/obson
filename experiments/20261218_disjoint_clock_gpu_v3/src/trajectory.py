"""Separate family of paired changes. Trajectories have no vote in the final decision."""

import csv

import numpy as np

from .curves import EXTRA, PRIMARY, compact
from .identity import CFG, atomic, read, save
from .statistics import dates, intervals
from .train import ARMS

REFERENCES = ("prior", "aligned", "stop")
METHODS = (*ARMS, *("disjoint_minus_" + k for k in REFERENCES))


def change(table, arm, step, key):
    a = table[step][arm]["development"]
    b = table[CFG["steps"]][arm]["development"]
    sign = -1 if key in ("false", "fresh_false", "leaving_false") else 1
    return (
        sign * (b["values"][key] - a["values"][key]),
        sign * np.subtract(b["influence"][key], a["influence"][key]),
    )


def label(d):
    # Always oriented towards improvement (including fewer false turns).
    tol = CFG["curve_tolerance"]
    if not d["informative"] or d["half_width"] >= CFG["gain"]:
        return "unresolved"
    if d["lo"] > 0 and d["gap"] >= tol:
        return "gain"
    if d["hi"] < 0 and d["gap"] <= -tol:
        return "loss"
    if d["lo"] > -tol and d["hi"] < tol:
        return "within_band"
    return "unresolved"


def both(labels):
    return labels[0] if all(x == labels[0] for x in labels) else "unresolved"


def trajectory(curves, days, metrics=PRIMARY):
    gaps = {}
    for seed in CFG["seeds"]:
        series = curves[str(seed)]
        points = series["points"]
        if (
            series["seed"] != seed
            or series["days"] != days.tolist()
            or [r["step"] for r in points] != CFG["marks"]
        ):
            raise ValueError("unaligned trajectories")
        table = {r["step"]: r["arms"] for r in points}
        if any(set(t) != set(ARMS) for t in table.values()):
            raise ValueError("missing trajectory")
        for base in CFG["curve_lags"]:
            for key in metrics:
                shifts = {arm: change(table, arm, base, key) for arm in ARMS}
                v, g = shifts["disjoint"]
                for ref in REFERENCES:
                    x, y = shifts[ref]
                    shifts["disjoint_minus_" + ref] = (v - x, g - y)
                for arm, value in shifts.items():
                    gaps[f"{seed}/{arm}/{key}/{base}"] = value
    out = intervals(gaps, days)
    for d in out["simultaneous"].values():
        d["label"] = label(d)
    rows = {}
    for arm in METHODS:
        rows[arm] = {}
        for key in metrics:
            a = {
                str(base): both(
                    [
                        out["simultaneous"][f"{seed}/{arm}/{key}/{base}"]["label"]
                        for seed in CFG["seeds"]
                    ]
                )
                for base in CFG["curve_lags"]
            }
            tail = list(a.values())[1:]
            late = both(tail) if tail else "unresolved"
            rows[arm][key] = dict(changes=a, late=late)
    out.update(
        summary=rows,
        tolerance=CFG["curve_tolerance"],
        selection="diagnostic_only",
        positive="improvement; false-turn sign reversed; minus means change in candidate advantage",
        old_step=CFG["reference_step"],
        last_step=CFG["steps"],
        starts=CFG["curve_lags"],
    )
    return out


def records(curves):
    for key, series in curves.items():
        for row in series["points"]:
            for arm in ARMS:
                d = row["arms"][arm]
                for dataset, values in (
                    ("train", d["train"]),
                    ("development", d["development"]["values"]),
                    ("last_epoch_loss", d.get("last_epoch_losses", {})),
                ):
                    for metric, value in values.items():
                        yield [
                            key,
                            arm,
                            row["step"],
                            row["epoch"],
                            dataset,
                            metric,
                            value,
                        ]


def diagnose(trends, decision):
    """Interpret the budget only. Never replace the original 82 comparisons."""
    result = {}
    for k in ("local", "full"):

        def below(ref, k=k):
            contrasts = [
                decision["simultaneous"][f"{s}_{k}_{ref}"] for s in CFG["seeds"]
            ]
            return all(
                d["informative"]
                and d["half_width"] < CFG["gain"]
                and d["hi"] < CFG["gain"]
                for d in contrasts
            )

        late = trends["summary"]["disjoint"][k]["late"]
        missing = [ref for ref in ("prior", "aligned") if below(ref)]
        if all(decision["checks"][str(s)][k] for s in CFG["seeds"]):
            state = "order_gate_met"
        elif late == "gain":
            state = "late_gain"
        elif late == "loss":
            state = "late_loss"
        elif late == "within_band" and missing:
            state = "limited_at_locked_budget"
        else:
            state = "unresolved"
        result[k] = dict(state=state, late=late, below_margin_against=missing)
    return result


def deliver_curves(work, p, reports, decision):
    from .dashboard import html

    curves = {}
    for seed in CFG["seeds"]:
        key = str(seed)
        data = read(work / "review" / f"curve-{seed}.json")
        for row in data["points"]:
            if row["step"] in (0, CFG["steps"]):
                for arm in ARMS:
                    terminal = reports[key][arm if row["step"] else "zero"]
                    if row["arms"][arm]["development"] != compact(terminal):
                        raise ValueError("unmatched trajectory endpoint")
        curves[key] = data
    trends = trajectory(curves, dates(p))
    trends["extra_trends"] = trajectory(curves, dates(p), EXTRA)
    trends["diagnosis"] = diagnose(trends, decision)
    trends["challenge_checks"] = decision.get("challenge", {}).get("checks")
    trends["attribution_supported"] = decision["conclusions"].get(
        "attribution_supported", False
    )
    folder = work / "download"
    save(folder / "trajectory.json", trends)
    with (
        atomic(folder / "curves.csv") as path,
        path.open("w", newline="", encoding="utf-8-sig") as f,
    ):
        out = csv.writer(f)
        out.writerow(["seed", "arm", "step", "epoch", "panel", "metric", "value"])
        out.writerows(records(curves))
    with atomic(folder / "curves.html") as path:
        path.write_text(html(curves, trends), encoding="utf-8")
    print("Paired learning curves", folder / "curves.html", flush=True)
