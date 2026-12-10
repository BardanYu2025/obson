"""Plot returned predictions and the original training logs without running a model."""

import argparse
import hashlib
import io
import json
import re
import tarfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
import numpy as np

DEST = Path(__file__).resolve().parent
COLORS = {"true": "#203855", "42": "#ba601e", "43": "#7941a2", "dct": "#087f73"}


def setup(font):
    if font:
        font_manager.fontManager.addfont(font)
        name = font_manager.FontProperties(fname=font).get_name()
        plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#a1adb6",
            "axes.labelcolor": "#324554",
            "text.color": "#23384b",
            "xtick.color": "#485c6a",
            "ytick.color": "#485c6a",
            "axes.unicode_minus": False,
        }
    )


def candles(ax, distances, quotes, color):
    for x, (o, h, low, c) in zip(distances, quotes):
        ax.vlines(x, low, h, color=color, linewidth=1.25, zorder=3)
        if abs(c - o) < 1e-6:
            ax.hlines(c, x - 0.29, x + 0.29, color=color, linewidth=1.25, zorder=4)
        else:
            ax.add_patch(
                Rectangle(
                    (x - 0.29, min(o, c)),
                    0.58,
                    abs(c - o),
                    facecolor=color if c < o else "white",
                    edgecolor=color,
                    linewidth=1.05,
                    zorder=4,
                )
            )


def observed_figure(series):
    lag = np.arange(511, -1, -1)
    labels = {
        "true": "实际行情",
        "42": "种子 42",
        "43": "种子 43",
        "dct": "同容量余弦压缩（DCT）",
    }
    fig = plt.figure(figsize=(11.3, 7.95))
    fig.subplots_adjust(
        left=0.085, right=0.977, bottom=0.113, top=0.882, hspace=0.54, wspace=0.20
    )
    grid = fig.add_gridspec(3, 2, height_ratios=[1.70, 1, 1])
    fig.text(
        0.083, 0.956, "同一段 PVC 行情，两个种子画出了什么", fontsize=20, weight="bold"
    )
    fig.text(
        0.084,
        0.912,
        "大商所 v2401   /   1 分钟   /   开训前固定的开发样本（面板第 1 窗）",
        fontsize=11,
        color="#4e6470",
    )
    ax = fig.add_subplot(grid[0, :])
    ax.axvspan(185, 216, color="#b9c6cf", alpha=0.30, lw=0)
    for k in ("true", "42", "43"):
        ax.plot(
            lag,
            series[k][:, 3],
            lw=1.45 if k == "true" else 1.8,
            color=COLORS[k],
            label=labels[k],
        )
    ax.axvline(200, linestyle=":", color="#6c838e", lw=1)
    ax.set(xlim=(511, 0), xticks=[511, 400, 300, 200, 100, 0], ylabel="收盘报价")
    ax.grid(axis="y", alpha=0.15)
    ax.legend(loc="lower left", ncol=3, fontsize=9, framealpha=0.93)
    ax.set_xlabel("距窗末的 K 线根数（左远右近），灰区如下放大")
    zoom = (lag >= 185) & (lag <= 216)
    ylo = min(x[zoom].min() for x in series.values()) - 1.8
    yhi = max(x[zoom].max() for x in series.values()) + 1.8
    for pos, k in enumerate(("true", "dct", "42", "43")):
        ax = fig.add_subplot(grid[1 + pos // 2, pos % 2])
        candles(ax, lag[zoom], series[k][zoom], COLORS[k])
        ax.axvline(200, linestyle=":", color="#687e8b", lw=1)
        ax.set(
            xlim=(216.7, 184.3),
            ylim=(ylo, yhi),
            xticks=[216, 208, 200, 192, 185],
            yticks=[5840, 5850, 5860, 5870],
        )
        ax.set_title(
            f"{labels[k]}    回看 200 根时收盘 {series[k][311, 3]:,.2f}",
            loc="left",
            fontsize=10.4,
            color=COLORS[k],
            pad=4,
        )
        ax.grid(axis="y", alpha=0.16)
        if pos % 2 == 0:
            ax.set_ylabel("原始报价")
    fig.text(
        0.085,
        0.039,
        "下方四图共用报价刻度。虚线标出 2023-12-13 14:27（北京时间）。空心为收≥开，实心为收<开。",
        fontsize=9,
        color="#526b77",
    )
    fig.savefig(DEST / "reconstruction.png", dpi=158)
    plt.close(fig)


def training_figure(audit, log):
    fig = plt.figure(figsize=(11.3, 6.75))
    fig.subplots_adjust(
        left=0.083, right=0.97, top=0.855, bottom=0.14, hspace=0.55, wspace=0.26
    )
    layout = fig.add_gridspec(2, 2, height_ratios=[1.05, 1])
    top = fig.add_subplot(layout[0, :])
    price = fig.add_subplot(layout[1, 0])
    turns = fig.add_subplot(layout[1, 1])
    fig.text(
        0.082, 0.945, "梯度上升时，同一批行情画得更准了吗", fontsize=19, weight="bold"
    )
    for seed in ("42", "43"):
        rows = re.findall(rf"^seed={seed} step=(\d+)/32768 .* grad=(\S+)$", log, re.M)
        xs, ys = np.array(rows, float).T
        top.scatter(
            xs,
            np.maximum(ys, 1e-3),
            s=2.8,
            alpha=0.17,
            color=COLORS[seed],
            linewidths=0,
        )
        upper = np.arange(1024, 32769, 1024)
        med = [np.median(ys[(xs > i - 1024) & (xs <= i)]) for i in upper]
        top.plot(upper - 512, med, lw=1.8, color=COLORS[seed], label="种子 " + seed)
        fixed = audit["training"][seed]["fixed_training_monitors"]
        steps = sorted(int(s) for s in fixed)
        values = [fixed[str(i)]["1"] for i in steps]
        price.plot(
            steps, [v["price_mae_bp"] for v in values], ".-", color=COLORS[seed], lw=1.6
        )
        turns.plot(
            steps,
            [50 * (v["peak_recall"] + v["valley_recall"]) for v in values],
            ".-",
            color=COLORS[seed],
            lw=1.6,
        )
    top.axhline(1, ls=":", color="#415667", lw=1)
    top.set_yscale("log")
    top.set_title(
        "全网梯度范数（裁剪前）  ·  淡点每 32 步，实线每 1,024 步取中位数，虚线为裁剪上限 1",
        fontsize=10,
        loc="left",
    )
    top.legend(loc="upper left", ncol=2, frameon=False)
    top.set_ylabel("梯度范数")
    price.set_title("四价平均误差（越低越好）", fontsize=11, loc="left")
    price.set_ylabel("基点")
    turns.set_title("峰、谷召回率的均值（越高越好）", fontsize=11, loc="left")
    turns.set_ylabel("百分比")
    for ax in (top, price, turns):
        ax.grid(axis="y", alpha=0.17)
        ax.set_xlim(-430, 33400)
        ax.set_xticks([0, 8192, 16384, 24576, 32768])
    price.set_xlabel("训练步数")
    turns.set_xlabel("训练步数")
    fig.text(
        0.083,
        0.043,
        "下方两图均使用相同的 8 个一分钟训练期监测窗口。初始模型可因频繁报峰谷而有召回，召回需结合精确率阅读。",
        fontsize=9,
        color="#526b77",
    )
    fig.savefig(DEST / "training.png", dpi=152)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--font", type=Path)
    config = parser.parse_args()
    audit = json.loads((DEST / "audit.json").read_text())
    with config.archive.open("rb") as stream:
        assert (
            hashlib.file_digest(stream, "sha256").hexdigest()
            == audit["provenance"]["outer_sha256"]
        )
        stream.seek(0)
        with tarfile.open(fileobj=stream) as outer:
            blob = outer.extractfile("download/development-review.tar.gz").read()
            log = outer.extractfile("babel-price-96g.log").read().decode()
    series = {}
    with tarfile.open(fileobj=io.BytesIO(blob)) as inner:
        for seed in ("42", "43"):
            with np.load(
                io.BytesIO(inner.extractfile(f"seed-{seed}/prices-1.npz").read()),
                allow_pickle=False,
            ) as z:
                series[seed] = z["state"][0]
                series["dct"] = z["dct"][0]
                series["true"] = z["true"][0]
    setup(config.font)
    observed_figure(series)
    training_figure(audit, log)


if __name__ == "__main__":
    main()
