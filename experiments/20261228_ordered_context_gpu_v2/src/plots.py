"""Self-contained UTF-8 reports. One point per measured snapshot, no smoothing."""

import csv
from .identity import CFG, atomic
import numpy as np


def table(data):
    for schedule in ("short", "long"):
        for arm in CFG["write"]:
            for step in CFG["short_curve" if schedule == "short" else "curve"]:
                v = (
                    data["static"]["fixed"]
                    if arm == "fixed"
                    else data[schedule][arm][str(step)]
                )
                a = v["same"]
                optim = v["optimizer_before_update"] or {}
                p = v.get("preservation", {})
                after = p.get("price", {}).get("reloaded", {})
                for group in ("all", "seen", "held"):
                    b = v["transfer"][group]
                    out = dict(
                        schedule=schedule,
                        arm=arm,
                        step=step,
                        actual_adam_steps=v["step_after"],
                        group=group,
                        windows=b["n"],
                        objective=a["training"]["objective"],
                        lr=optim.get("lr"),
                        gradient_before=optim.get("gradient_before"),
                        max_row_fraction_before=optim.get("max_row_fraction_before"),
                        pivot_ratio=max(v["geometry"]["pivot_ratio"]),
                        axis_movement=max(v["geometry"]["axis_relative_to_start"]),
                        training_error=a["training"]["error"],
                        same=a["new_windows"][group]["error"],
                        background=b["background_error"],
                        balanced=b["balanced"],
                        hard=b["four"],
                        positive=b["hard_positive"],
                        negative=b["hard_negative"],
                        displacement=v["geometry"]["record_relative_to_start"],
                        inverse=v["inverse_relative"],
                        price_mae=after.get("full", {}).get("mae"),
                        price_joint=after.get("full", {}).get("joint"),
                        old_mae=after.get("far", {}).get("mae"),
                        recent_mae=after.get("recent", {}).get("mae"),
                        turns=after.get("grid_turn", {}).get("recall"),
                        false_turns=after.get("grid_turn", {}).get("false"),
                        wick=p.get("worst_wick_ticks"),
                    )
                    for i, k in enumerate(data["six"]):
                        out["train_" + k] = a["training"]["six"][i]
                        out["new_" + k] = a["new_windows"][group]["six"][i]
                    # Training and price audits use shared panels, not held-only samples.
                    if group != "all":
                        for k in out:
                            if k.startswith("train_") or k in (
                                "objective",
                                "lr",
                                "gradient_before",
                                "max_row_fraction_before",
                                "pivot_ratio",
                                "axis_movement",
                                "training_error",
                                "displacement",
                                "inverse",
                                "price_mae",
                                "price_joint",
                                "old_mae",
                                "recent_mae",
                                "turns",
                                "false_turns",
                                "wick",
                            ):
                                out[k] = None
                    yield out


def small_fits(data):
    for schedule in ("short", "long", "static"):
        for arm, series in data[schedule].items():
            if schedule == "static":
                series = {"0": series}
            for step, v in series.items():
                tr = v.get("transfer", v)
                for size, draws in tr["read_n"].items():
                    for draw, subsets in draws.items():
                        for group, r in subsets.items():
                            yield dict(
                                schedule=schedule,
                                arm=arm,
                                step=int(step),
                                size=int(size),
                                draw=draw,
                                group=group,
                                background=r["background_error"],
                                balanced=r["balanced"],
                                four=r["four"],
                                positive=r["hard_positive"],
                                negative=r["hard_negative"],
                            )


def sheet(path, rows):
    with atomic(path) as tmp, tmp.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def plot(folder, seed, data):
    rows = list(table(data))
    sheet(folder / "curves.csv", rows)
    sheet(folder / "reader-sizes.csv", list(small_fits(data)))
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="1600" viewBox="0 0 1200 1600"><rect width="100%" height="100%" fill="#fafbfc"/><g font-family="sans-serif">'
    ]

    def text(x, y, s, size=16, c="#1e3348"):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}">{s}</text>')

    def line(x, y, x1, y1, c="#d6dde5"):
        parts.append(f'<path d="M{x} {y} L{x1} {y1}" stroke="{c}"/>')

    text(35, 45, f"关系写入 · {seed} · 短日程虚线，长日程实线", 26)
    colors = dict(
        trained="#007765", shuffled="#b65319", fixed="#677084", raw_trained="#6355af"
    )
    for i, (k, label) in enumerate(
        zip(colors, ["正确配对", "错配", "固定随机", "原价同预算"], strict=True)
    ):
        text(45 + 200 * i, 82, label, 19, colors[k])
    text(
        35,
        115,
        "横轴为更新步数。固定随机组复用初值。灰色竖线为短日程末步。不同面板的纵轴范围独立。",
    )
    metrics = [
        ("objective", "训练目标 ↓", "all"),
        ("displacement", "记录相对初值的变化", "all"),
    ]
    for key, name in [
        ("same", "新行情同题误差 ↓"),
        ("background", "陌生背景误差 ↓"),
        ("balanced", "新跨度均衡准确率 ↑"),
        ("hard", "困难四问全对率 ↑"),
    ]:
        metrics.extend(
            [
                (key, prefix + name, g)
                for g, prefix in (("seen", "原品种 · "), ("held", "单列品种 · "))
            ]
        )
    metrics.extend(
        [
            ("price_mae", "抽样四价 MAE（对数基点）↓", "all"),
            ("wick", "影线响应相对旧模型最大变化（档）↓", "all"),
            ("turns", "抽样转折召回 ↑", "all"),
            ("false_turns", "抽样转折误报 ↓", "all"),
        ]
    )
    for index, (key, label, group) in enumerate(metrics):
        left, top = 125 + 580 * (index % 2), 165 + 202 * (index // 2)
        text(left - 65, top, label, 18)
        subset = [v for v in rows if v["group"] == group and v[key] is not None]
        if not subset:
            continue
        lo, hi = min(v[key] for v in subset), max(v[key] for v in subset)
        margin = max(0.05 * (hi - lo), 1e-9)
        lo, hi = lo - margin, hi + margin
        x = lambda s: left + 425 * s / CFG["epochs"]
        y = lambda a: top + 145 - 120 * (a - lo) / (hi - lo)
        for r in np.linspace(lo, hi, 3):
            text(left - 104, y(r) + 5, f"{r:.5g}", 14)
            line(left, y(r), left + 425, y(r))
        for s in [0, CFG["short_epochs"], CFG["epochs"] // 2, CFG["epochs"]]:
            text(x(s) - 9, top + 166, str(s), 14)
        line(x(CFG["short_epochs"]), top + 25, x(CFG["short_epochs"]), top + 145)
        for arm, color in colors.items():
            for sched in ("long", "short"):
                if arm == "fixed" and sched == "short":
                    continue
                pts = [
                    (x(v["step"]), y(v[key]))
                    for v in subset
                    if v["arm"] == arm and v["schedule"] == sched
                ]
                if not pts:
                    continue
                points = " ".join(f"{u:.3f},{v:.3f}" for u, v in pts)
                style = 'stroke-dasharray="5,4"' if sched == "short" else ""
                parts.append(
                    f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.2" {style}/>'
                )
                for u, v in pts:
                    parts.append(f'<circle cx="{u}" cy="{v}" r="2.7" fill="{color}"/>')
    parts.append("</g></svg>")
    with atomic(folder / "curves.svg") as tmp:
        tmp.write_text("\n".join(parts), encoding="utf-8")
