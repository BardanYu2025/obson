"""Arithmetic review only, including sealed checks, denominators and SNR strata."""

import json
from pathlib import Path
import numpy as np

root = Path(__file__).parent
load = lambda name: json.loads((root / f"{name}.json").read_text())
decision = load("decision")
keys = ["length", "joint", "far", "recall", "false", "mae_present"]
arms = {
    "price": "原价格",
    "jac": "加响应",
    "uniform": "等权变化",
    "margin": "小幅优先",
    "jac_uniform": "等权变化＋响应",
    "jac_margin": "小幅优先＋响应",
}


def values(q):
    return [q[k] for k in keys]


def summarize(x):
    h = x["audit"]
    n = np.array(x["flips"])
    assert (n[:, 0] + n[:, 2] == n[:, 5]).all() and n[:, 5].sum() == 1536 * 14
    F = (
        np.array(
            [q["by_position"] for b in ("shadow", "extra", "confirm") for q in h[b]]
        )
        .reshape(3, 2, 16)
        .mean(0)
    )
    v = [
        [q["localized"] for q in h[b]] for b in ("shadow", "extra", "confirm", "blind")
    ]
    stats = {}
    for name in ("confirm", "blind"):
        stats[name] = np.mean([values(u) for u in x[name]], axis=0).tolist()
    stats["first"] = values(x["metrics"]["4608"])
    c = list(x["curves"].values())
    assert sum(y["n"] for y in c) == 4608
    return dict(
        scores=stats,
        wick=v,
        worst=F.min(),
        side=int(np.unravel_index(F.argmin(), F.shape)[0]),
        position=int(np.unravel_index(F.argmin(), F.shape)[1]) + 1,
        flips=x["flips"],
        neg=np.average(
            [z["negative"] for z in c], weights=[z["n"] for z in c], axis=0
        ).tolist(),
        order=[y["pair_order"] for y in h["contrast"].values()],
        seconds=x["seconds"],
    )


def check(a, b):
    passes = {}
    for batch, pre in [("first", ""), ("confirm", "fresh_"), ("blind", "blind_")]:
        l, j, f, r, m, _ = b["scores"][batch]
        _, oj, of, orr, om, _ = a["scores"][batch]
        for k, v in zip(
            keys,
            [
                l >= 0.9,
                j >= max(0.5, oj - 0.02),
                f >= max(0.4, of - 0.02),
                r >= orr - 0.02,
                m <= om + 0.02,
            ],
        ):
            passes[pre + ("turn" if k == "recall" else k)] = v
    for key, u, z in zip(
        ("shadow", "extra", "confirm", "blind_shadow"), a["wick"], b["wick"]
    ):
        passes[key] = min(z) >= 0.5 and all(p - q >= 0.2 for p, q in zip(z, u))
    passes["each_position"] = b["worst"] >= 0.5
    passes["order"] = min(b["order"]) >= 0.8
    return passes


def main():
    s = {}
    for seed in ("381", "382"):
        x = {arm: load(f"{arm}-{seed}") for arm in arms}
        assert all(
            t["steps"] == 4608 and t["arm"] == a and str(t["seed"]) == seed
            for a, t in x.items()
        )
        assert all(
            len({t[k] for t in x.values()}) == 1 for k in ("initial", "stream", "signs")
        )
        s[seed] = y = {k: summarize(v) for k, v in x.items()}
        for name, refs in decision["checks"][seed].items():
            for base, row in refs.items():
                assert check(y[base], y[name]) == row
    assert all(
        [[q[0], q[2], q[5]] for q in v["flips"]]
        == [[q[0], q[2], q[5]] for q in s["381"]["price"]["flips"]]
        for r in s.values()
        for v in r.values()
    )
    sel = [
        a
        for a in ("jac_uniform", "jac_margin")
        if all(
            all(all(check(s[seed][r], s[seed][a]).values()) for r in ("price", a[4:]))
            for seed in s
        )
    ]
    assert (
        sel == decision["qualified"] and (sel[0] if sel else None) == decision["first"]
    )
    with (root / "summary.json").open("x") as f:
        json.dump(
            dict(scores_order=keys, rechecked=True, summary=s),
            f,
            indent=2,
            allow_nan=False,
        )
        f.write("\n")
    m = [
        "# 方向余量对照明细",
        "",
        "末步判定。各率为百分比。每次合成一条完整历史，同段所有前缀相关。相同题目用于两个种子，不把它们当成额外独立行情。三张价格表依次为 192 条母窗和两份各 8 批、每批 192 条的等批均值。每批联合 26,112 个前缀位置，远端 6,912 个，末行转折共 2,688 个候选。",
        "",
    ]
    pct = lambda v: f"{100 * v:.2f}"

    def row(cells):
        return "| " + " | ".join(map(str, cells)) + " |"

    for key, title in (
        ("first", "原母窗"),
        ("confirm", "上一轮增加的八批"),
        ("blind", "本次新八批"),
    ):
        m += [
            "## " + title,
            "",
            "| 种子 | 方法 | 长度 | 联合 | 远端 | 召回 | 误报 | 已读误差，基点 |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for seed, r in s.items():
            for a, v in r.items():
                y = v["scores"][key]
                m.append(row([seed, arms[a], *map(pct, y[:5]), f"{y[-1]:.4f}"]))
        m += [""]
    m += [
        "## 修改某一根的影线",
        "",
        "每批每侧 512 题，表格单元为上影 / 下影。最弱位置沿用原三批，每侧共 96 题。原次序题每截点各 512 对。",
        "",
        "| 种子 | 方法 | 4401 | 7103 | 31830 | 新 78921 | 最弱位置 | 先后 12 / 16 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    pair = lambda x: " / ".join(map(pct, x))
    for seed, r in s.items():
        for a, v in r.items():
            weak = str(v["position"]) + ["上", "下"][v["side"]] + " " + pct(v["worst"])
            m.append(
                row([seed, arms[a], *map(pair, v["wick"]), weak, pair(v["order"])])
            )
    m += [
        "",
        "## 两条涨跌中更小的一条有多大",
        "",
        "只用本次新增八批。两相邻收盘变化最小绝对值分档。表格每格为漏报数 / 误报数，同一候选位置只计一次。单位为对数基点。",
        "",
    ]
    n = s["381"]["price"]["flips"]
    m += [
        "| 种子 | 方法 | ≤0.05 | (0.05, 0.15] | (0.15, 0.5] | >0.5 | 错长位置 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    m.append(
        row(["两种子", "真转折 / 真非转折", *[f"{r[0]} / {r[2]}" for r in n], "—"])
    )
    for seed, r in s.items():
        for a, v in r.items():
            m.append(
                row(
                    [
                        seed,
                        arms[a],
                        *[f"{z[1]} / {z[3]}" for z in v["flips"]],
                        sum(y[4] for y in v["flips"]),
                    ]
                )
            )
    m += [
        "",
        "## 每步梯度与训练进度",
        "",
        "梯度列依次为加入对应变化项后的价格梯度与响应梯度有冲突的步数比例、原主项与响应梯度有冲突的比例。参照也计算响应梯度但不施加。学习曲线栏依次为远端、转折召回和首批影线较弱侧通过率。日志还含每段 5 项均值，依次是误差尺度、上述两种余弦、两种变化项之间的余弦、加权响应与对应价格梯度的范数比。",
        "",
        "| 种子 | 方法 | 合并 / 原主梯度冲突比例 | 768 | 1536 | 2304 | 3072 | 3840 | 4608 | 耗时秒 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for seed, r in s.items():
        for a, v in r.items():
            x = load(f"{a}-{seed}")["metrics"]
            m.append(
                row(
                    [
                        seed,
                        f"[{arms[a]}]({a}-{seed}.json)",
                        pair(v["neg"][:2]),
                        *[
                            pair([q["far"], q["recall"], min(q["shadow"])])
                            for q in [x[str(i)] for i in range(768, 4609, 768)]
                        ],
                        round(v["seconds"], 1),
                    ]
                )
            )
    with (root / "tables.md").open("x") as f:
        f.write("\n".join(m) + "\n")


if __name__ == "__main__":
    main()
