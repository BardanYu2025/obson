"""Read only the locked forecasts. Compare size and head effects on exactly the same queries."""

import csv
import math
import numpy as np
from .identity import CFG, read, atomic
from .ladder import SIZES
from .horizon import SPEC
from .readers import METHODS
from .forecast import errors
from .skill import pool
from .scaled import KEYS

COLS = ("direction", "close", "volatility")
COLORS = ("#137C72", "#3558A0", "#C56227")


def collect(work, arm):
    root = work / arm
    rows = []
    paired = {}
    with np.load(root / "future_scores/outcomes.npz", allow_pickle=False) as truth:
        for task in SPEC["primary"]:
            kind, num = task.split("_")
            col = COLS.index(kind)
            use = np.isfinite(truth[num]).all(1)
            y = truth[num][use]
            losses = {}
            for size in SIZES:
                source = root / ("predict_" + size)
                info = read(source / "result.json")["fits"][num]
                report = read(root / ("future_scores_" + size) / "result.json")[
                    "questions"
                ][task]
                with np.load(
                    source / f"predictions-{num}.npz", allow_pickle=False
                ) as preds:
                    np.testing.assert_array_equal(preds["ids"], truth["ids"])
                    for key in KEYS:
                        spec = info["sources"][key]
                        for method in METHODS:
                            name = method + "_" + key
                            if method == "cosine":
                                epoch = train = steps = None
                                cal = spec["cosine_calibration"][col]
                            else:
                                epoch = spec["selected"][method][col]
                                line = next(
                                    s for s in spec["curve"] if s["epoch"] == epoch
                                )
                                train = line[method]["train"][col]
                                cal = line[method]["calibration"][col]
                                steps = line["updates"]
                            loss = errors(y, preds[name][use])[:, col]
                            if (
                                abs(float(loss.mean()) - report["mean_error"][name])
                                > 1e-8
                            ):
                                raise ValueError("curve and scored loss disagree")
                            rows.append(
                                dict(
                                    arm=arm,
                                    task=task,
                                    features=key,
                                    reader=method,
                                    size=size,
                                    train_n=info["n"],
                                    epoch=epoch,
                                    updates=steps,
                                    train_error=train,
                                    calibration_n=info["validation_n"],
                                    calibration_error=cal,
                                    forward_n=info["forward_n"],
                                    forward_error=spec["forward_check"][method][col],
                                    dev_n=len(y),
                                    dev_error=float(loss.mean()),
                                    naive=report["mean_error"]["naive"],
                                    same_reader_raw=report["mean_error"][
                                        method
                                        + (
                                            "_raw_scale"
                                            if key.endswith("_scale")
                                            else "_raw"
                                        )
                                    ],
                                )
                            )
                            if key in ("content", "content_scale"):
                                losses[size + "/" + name] = loss
            diffs = {}
            for k in ("content", "content_scale"):
                for m in METHODS:
                    for s, t in zip(SIZES, SIZES[1:]):
                        a, b = (v + "/" + m + "_" + k for v in (s, t))
                        diffs[b + " vs " + a] = losses[a] - losses[b]
                for s in SIZES:
                    diffs[s + "/mlp vs linear/" + k] = (
                        losses[s + "/linear_" + k] - losses[s + "/mlp_" + k]
                    )
            mat = np.column_stack(list(diffs.values()))
            boot, _ = pool(mat, truth["blocks"][use])
            paired[task] = {
                key: dict(
                    gain=float(mat[:, i].mean()),
                    ci95=np.quantile(boot[:, i], [0.025, 0.975]).tolist(),
                )
                for i, key in enumerate(diffs)
            }
    return rows, paired


def plot(rows, stream):
    stream.write("""<!doctype html><html lang="zh"><meta charset="utf-8"><title>冻结向量的样本规模曲线</title>
<style>body{font:16px system-ui;color:#17253b;background:#f4f6fa;margin:4vw}article{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:12px}svg{background:white;border-radius:10px;width:100%}text{font:12px system-ui;fill:#435063}b{margin-right:18px}</style>
<h1>同一批行情，读头多看历史有用吗？</h1><p>横轴为合格训练窗口数，三档等距排列。纵轴为开发期误差，越低越好。每图独立刻度，悬停查看具体数值。灰色虚线为朴素对照。完整对照和拟合误差见 CSV。</p>""")
    for arm in CFG["arms"]:
        for key, label in (
            ("content", "只用学习向量"),
            ("content_scale", "额外提供价格尺度"),
        ):
            stream.write(f"<h2>{arm}　{label}</h2><p>")
            for color, tag in zip(COLORS, ("线性", "非线性", "余弦近邻"), strict=True):
                stream.write(f'<b style="color:{color}">● {tag}</b>')
            stream.write("</p><article>")
            for task, title in zip(
                SPEC["primary"],
                ("下一分钟方向 · Brier", "下一分钟收盘 · 基点", "十五分钟波动 · 基点"),
                strict=True,
            ):
                data = {
                    (r["reader"], r["size"]): r
                    for r in rows
                    if (r["arm"], r["features"], r["task"]) == (arm, key, task)
                }
                values = [r[k] for r in data.values() for k in ("naive", "dev_error")]
                lo, hi = min(values), max(values)
                pad = max((hi - lo) * 0.12, 1e-7)
                lo, hi = lo - pad, hi + pad

                def yy(v):
                    return 202 - 150 * (v - lo) / (hi - lo)

                stream.write(
                    f'<svg viewBox="0 0 400 248"><text x="15" y="25" style="font-weight:bold">{title}</text>'
                )
                for value in np.linspace(lo, hi, 4):
                    y = yy(value)
                    stream.write(
                        f'<path stroke="#e4e9f1" d="M85 {y}H382"/><text x="8" y="{y + 4}">{value:.6g}</text>'
                    )
                for i, size in enumerate(SIZES):
                    row = data[METHODS[0], size]
                    stream.write(
                        f'<text text-anchor="middle" x="{104 + 125 * i}" y="229">{row["train_n"]:,}</text>'
                    )
                for name, color in [("naive", "#8791a2"), *zip(METHODS, COLORS)]:
                    points = []
                    for i, size in enumerate(SIZES):
                        v = (
                            data[METHODS[0], size]["naive"]
                            if name == "naive"
                            else data[name, size]["dev_error"]
                        )
                        if not math.isfinite(v):
                            raise ValueError("invalid curve")
                        x, y = 104 + 125 * i, yy(v)
                        points.append(f"{x},{y}")
                        stream.write(
                            f'<circle fill="{color}" cx="{x}" cy="{y}" r="4"><title>{name} {size} {v:.9g}</title></circle>'
                        )
                    dash = "5 3" if name == "naive" else "none"
                    stream.write(
                        f'<polyline points="{" ".join(points)}" stroke="{color}" stroke-width="2" fill="none" stroke-dasharray="{dash}"/>'
                    )
                stream.write("</svg>")
            stream.write("</article>")
    stream.write("</html>")


def export(work, folder):
    rows = []
    evidence = {}
    for arm in CFG["arms"]:
        block, evidence[arm] = collect(work, arm)
        rows += block
    with (
        atomic(folder / "curves.csv") as tmp,
        tmp.open("w", encoding="utf-8-sig", newline="") as f,
    ):
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with atomic(folder / "curves.html") as tmp, tmp.open("w", encoding="utf8") as f:
        plot(rows, f)
    return dict(
        rows=len(rows),
        paired_descriptive=evidence,
        positive_gain="first named reader or larger size reduced error",
    )
