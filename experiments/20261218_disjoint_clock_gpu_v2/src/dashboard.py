"""Self-contained plots, no JS libraries or network requests."""

from .curves import PRIMARY
from .identity import CFG
from .train import ARMS

NAMES = {
    "prior": "A 原配方",
    "aligned": "B 同分钟",
    "disjoint": "C 互补分钟",
    "stop": "D 截断梯度",
}
LABEL = {
    "local": "交错分钟的局部顺序",
    "full": "完整窗口的顺序",
    "direct_regions": "全窗方向 · 完整记录",
    "direct_range_bands": "全窗振幅 · 完整记录",
    "structure_regions": "全窗方向 · 只用结构",
    "structure_range_bands": "全窗振幅 · 只用结构",
    "far": "早段方向 · 完整记录",
    "profile": "早段振幅 · 完整记录",
    "structure_far": "早段方向 · 只用结构",
    "structure_profile": "早段振幅 · 只用结构",
    "turn": "相邻两窗都认对峰谷 · F1",
    "false": "非转折误报率 ↓",
    "flat": "全平误报 ↓",
    "one_flat": "单侧平误报 ↓",
    "same_sign": "同向误报 ↓",
    "missed": "真实转折漏报 ↓",
    "reversed": "峰谷报反 ↓",
    "single_turn": "单次峰谷 · F1",
    "ohlc_bp": "四价平均误差 · 对数基点 ↓",
}
COLORS = {
    "prior": "#4b6079",
    "aligned": "#9258b2",
    "disjoint": "#00776d",
    "stop": "#c65c19",
}
STATUS = {
    "gain": "改善",
    "loss": "退化",
    "within_band": "变化在 ±1 分内",
    "unresolved": "未决",
}


def chart(curves, metric, train=False):
    lines = {}
    vals = []
    factor = 1 if metric == "ohlc_bp" else 100
    for seed, series in curves.items():
        for arm in ARMS:
            values = []
            for row in series["points"]:
                a = row["arms"][arm]
                d = a["train"] if train else a["development"]["values"]
                val = d[metric]
                if val is not None:
                    values.append((row["epoch"], val * factor))
                    vals.append(val * factor)
            lines[seed, arm] = values
    if not vals:
        return "<p>该分层无可用样本</p>"
    width = max(vals) - min(vals)
    pad = max(width * 0.10, 1)
    lo = max(0, min(vals) - pad)
    hi = max(vals) + pad
    if factor == 100:
        hi = min(100, hi)

    def x(i):
        return 51 + i * 424 / CFG["epochs"]

    def y(v):
        return 187 - 159 * (v - lo) / (hi - lo)

    out = []
    for seed in curves:
        s = [
            f'<svg viewBox="0 0 500 218" role="img" aria-label="{LABEL[metric]}，种子 {seed}"><text x="51" y="16">种子 {seed}</text>'
        ]
        for j in range(5):
            v = lo + j * (hi - lo) / 4
            s.append(
                f'<path d="M51 {y(v)} H475" stroke="#dfe6eb"/><text x="44" y="{y(v) + 4}" text-anchor="end">{v:.1f}</text>'
            )
        for epoch in range(0, CFG["epochs"] + 1, max(1, CFG["epochs"] // 6)):
            s.append(
                f'<text x="{x(epoch)}" y="207" text-anchor="middle">{epoch}</text>'
            )
        old = x(CFG["reference_step"] / CFG["per_epoch"])
        s.append(
            f'<path d="M{old} 23 V187" stroke="#708899" stroke-dasharray="4,4"/><text x="{old + 6}" y="16">旧预算</text>'
        )
        for arm in ("prior", "aligned", "stop", "disjoint"):
            color = COLORS[arm]
            series = lines[seed, arm]
            points = " ".join(f"{x(i):.2f},{y(v):.2f}" for i, v in series)
            weight = 3 if arm == "disjoint" else 1.7
            s.append(
                f'<g class="{arm}"><polyline points="{points}" fill="none" stroke="{color}" stroke-width="{weight}"/>'
            )
            for i, v in series:
                s.append(
                    f'<circle cx="{x(i)}" cy="{y(v)}" r="3.2" fill="{color}"><title>{NAMES[arm]} · 第 {i} 轮 · {v:.3f}</title></circle>'
                )
            s.append("</g>")
        out.append("".join(s) + "</svg>")
    return (
        f'<article id="{"train" if train else "dev"}-{metric}"><h3>'
        + LABEL[metric]
        + "</h3><div>"
        + "".join(out)
        + "</div></article>"
    )


def html(curves, trends):
    state = {
        "order_gate_met": "顺序条件达到，仍需检查代价",
        "late_gain": "后期仍有改善，训练上限未决",
        "late_loss": "后期出现退化",
        "limited_at_locked_budget": "后期变化有限，本预算下未达到目标增益",
        "unresolved": "证据不足",
    }
    headline = "　·　".join(
        LABEL[k] + "　" + state[trends["diagnosis"][k]["state"]]
        for k in ("local", "full")
    )
    starts = trends["starts"]
    last = CFG["epochs"]
    header = "".join(f"<th>第 {k // CFG['per_epoch']} → {last} 轮</th>" for k in starts)
    rows = []
    for key in PRIMARY:
        data = trends["summary"]["disjoint"][key]
        cells = "".join(
            "<td>" + STATUS[data["changes"][str(k)]] + "</td>" for k in starts
        )
        rows.append("<tr><td>" + LABEL[key] + "</td>" + cells + "</tr>")
    comparison = []
    for key in PRIMARY:
        cells = "".join(
            "<td>" + STATUS[trends["summary"][arm][key]["late"]] + "</td>"
            for arm in [
                *ARMS,
                "disjoint_minus_prior",
                "disjoint_minus_aligned",
                "disjoint_minus_stop",
            ]
        )
        comparison.append("<tr><td>" + LABEL[key] + "</td>" + cells + "</tr>")
    nav = "".join(
        f"<label style=\"color:{COLORS[a]}\"><input type=\"checkbox\" checked onchange=\"document.querySelectorAll('.{a}').forEach(n=>n.style.display=this.checked?'':'none')\"> {NAMES[a]}</label>"
        for a in ARMS
    )
    charts = "".join(chart(curves, k) for k in LABEL)
    fit = "".join(
        chart(curves, k, True)
        for k in ("local", "full", "far", "profile", "turn", "false")
    )
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Babel · 学习曲线</title>
<style>
body{{color:#153343;background:#f3f6f8;font:16px/1.6 -apple-system,BlinkMacSystemFont,system-ui,sans-serif;max-width:1120px;margin:auto;padding:24px}}
article,nav,section{{background:white;border:1px solid #dce6ea;border-radius:14px;padding:16px;margin:14px 0}}
nav{{position:sticky;top:0;z-index:1;display:flex;flex-wrap:wrap;gap:14px;font-weight:600}}article div{{display:grid;grid-template-columns:1fr 1fr;gap:14px}}
h1,h2,h3{{margin:0 0 6px}}h2{{margin-top:32px}}svg{{width:100%;font-size:12px;fill:#446070}}circle:hover{{r:6}}section{{overflow:auto}}table{{border-collapse:collapse;width:100%;white-space:nowrap}}th,td{{text-align:left;border-bottom:1px solid #e7ecef;padding:8px}}p{{color:#476273}}@media(max-width:680px){{article div{{grid-template-columns:1fr}}body{{padding:8px}}}}
article,h2,details{{scroll-margin-top:96px}}summary{{font-weight:630;cursor:pointer}}a{{font-weight:500;color:#1c5672}}
</style>
<h1>多训练之后，哪项能力还在变化？</h1>
<p>每组 {last} 轮 · {CFG["steps"]:,} 步 · 两个种子分别画线。横轴为训练轮数，虚线标记原预算。纵轴为百分制，四价误差单列。箭头向下代表越低越好。勾选组别即可比较，悬停查看数值。</p>
<p><strong>{headline}</strong></p><nav>{nav}<a href="#dev-local">顺序</a><a href="#dev-direct_regions">整体</a><a href="#dev-turn">峰谷</a><a href="#dev-false">误报</a><a href="#fit">训练</a><a href="#changes">变化表</a></nav>
<section><details id="changes"><summary>展开 C 组第 8、16、20 轮与末轮对比</summary>
<p>每列比较末轮与指定轮次。诊断单独作同时区间校正，改善或退化需变化至少 1 分且方向明确。误报下降计改善。未决包括两个种子不一致、变化过小或误差界不清。正式判断只用末步。</p>
<table><tr><th>能力</th>{header}</tr>{"".join(rows)}</table></details></section>
<section><details><summary>展开四组后期变化与相对优势对比</summary>
<p>第 24 轮分别与第 16、20 轮比较，两个种子与两段比较都须一致。最后三列检查 C 的优势有没有扩大。变化在 ±1 分内仅指这些测量点的区间，不能证明已达到能力上限。</p>
<table><tr><th>能力</th><th>A</th><th>B</th><th>C</th><th>D</th><th>C 相对 A</th><th>C 相对 B</th><th>C 相对 D</th></tr>{"".join(comparison)}</table></details></section>
<h2>固定开发行情</h2><p>同一组行情反复评分，时间点不会增加独立样本。全窗方向与振幅合并远、中、近段的有效题目。早段按品种和两类等权。结构读取去掉逐根列。转折按同一历史时刻在 64 个窗口内追踪。</p>{charts}
<h2 id="fit">固定训练行情</h2><p>训练中的行情对只含相邻两个满窗。看各自趋势，避免直接比较两套样本的绝对分数。</p>{fit}</html>"""
