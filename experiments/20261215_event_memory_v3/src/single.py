"""Frozen, paired readback. No checkpoint access, no fitting on development windows."""

import json

import numpy as np
import torch

from .common import DESIGN, EVALUATION, ROOT, atomic, save_json, sha
from .prices import targets, quotes
from .score import turn_profile
from .transfer import standardize

CFG = DESIGN["single_row"]
FILES = ("single-row.json", "single-row.npz", "single-row.md")
BANDS = [(0, 512)] + [(i, i + 64) for i in range(0, 512, 64)]


def compact(actual):
    """One equal-size transparent codec. The first open is extra for both methods."""
    coeff = []
    for v, k in zip(
        np.moveaxis(targets(actual), -1, 0), CFG["cosine_counts"], strict=True
    ):
        n = v.shape[1]
        basis = np.cos(
            np.pi * (np.arange(n)[:, None] + 0.5) * np.arange(k) / n
        ) * np.sqrt(2 / n)
        basis[:, 0] /= np.sqrt(2)
        coeff.append(((v @ basis) / 32).astype("f2"))
    code = np.concatenate(coeff, 1)
    if code[0].nbytes != 512 or not np.isfinite(code).all():
        raise ValueError("Invalid fixed codec")
    return code


def expand(code, anchor):
    fields = []
    i = 0
    for k in CFG["cosine_counts"]:
        basis = np.cos(
            np.pi * (np.arange(512)[:, None] + 0.5) * np.arange(k) / 512
        ) * np.sqrt(2 / 512)
        basis[:, 0] /= np.sqrt(2)
        fields.append((code[:, i : i + k].astype("f8") * 32) @ basis.T)
        i += k
    out = np.stack(fields, -1)
    out[..., 2:] = np.maximum(out[..., 2:], 0)
    out[:, 0, 1] = out[:, 0, 0]
    return quotes(
        torch.from_numpy(out), torch.as_tensor(np.array(anchor, dtype="f8", copy=True))
    ).numpy()


def ridge_close(a, b, y):
    if a.shape != (len(y), 256) or b.shape[1:] != (256,) or y.shape[1:] != (512,):
        raise ValueError("Mismatched linear readout")
    if (
        not all(np.isfinite(v).all() for v in [a, b, y])
        or a.dtype != np.float16
        or b.dtype != np.float16
    ):
        raise ValueError("Invalid frozen vectors or labels")
    u, v = standardize(a.astype("f8"), b.astype("f8"))
    avg = y.mean(0)
    weights = np.linalg.solve(
        u.T @ u + np.eye(256) * CFG["ridge_factor"] * len(u), u.T @ (y - avg)
    )
    return v @ weights + avg


def bridge(c):
    # Residual to each path's OWN first-open to last-close line. Last coordinate is identically zero.
    return c - c[:, -1:] * (np.arange(1, 513) / 512)


def closes(x):
    return 1e4 * np.log(x[:, :, 3] / x[:, :1, 0])


def profiles(a):
    return np.array(
        [turn_profile(c, EVALUATION["turn_deadband_log_bp"])[:2] for c in a]
    )


def location(observed, called, start=0, stop=512):
    # Preserve every window, band, peak/valley count and number of calls.
    # Under uniformly permuted eligible centers, expected hits equal T*P/N per sign.
    hits = (observed[:, :, start:stop] & called[:, :, start:stop]).sum((1, 2))
    expected = np.zeros(len(hits), dtype="f8")
    for left in range(start, stop, 64):
        part = slice(max(1, left), min(511, left + 64, stop))
        expected += (observed[:, :, part].sum(2) * called[:, :, part].sum(2)).sum(1) / (
            part.stop - part.start
        )
    return hits, expected


def paired_gain(ref, candidate, blocks):
    # Original block is the resampling unit; all instruments in a block stay together.
    from .same_window import block_delta

    result = block_delta(ref - candidate, blocks)
    r = float(ref.mean())
    result.update(
        relative=result["gain"] / r if r > 1e-10 else None,
        clear=bool(
            result["support"]
            and result["lower95"] > 0
            and r > 1e-10
            and result["gain"] >= CFG["gain"] * r
        ),
    )
    return result


def compare(actual, prices, probes, blocks):
    if not len(actual) or any(
        x.shape != actual.shape or not np.isfinite(x).all() or x.min() <= 0
        for x in [actual, *prices.values()]
    ):
        raise ValueError("Invalid matched price panel")
    for x in prices.values():
        np.testing.assert_allclose(x[:, 0, 0], actual[:, 0, 0], rtol=1e-7, atol=1e-9)
    target = closes(actual)
    vals = {k: closes(x) for k, x in prices.items()}
    vals.update(probes)
    if any(v.shape != target.shape or not np.isfinite(v).all() for v in vals.values()):
        raise ValueError("Invalid close trajectory")
    q = bridge(target)
    true_turn = profiles(actual[:, :, 3])
    # lag 0 is the latest bar. Charge an edge to its right endpoint, a turn to its center.
    from .same_window import block_delta

    localization = {}
    errors = {}
    reports = {}
    for name, c in vals.items():
        path = bridge(c)
        diff = c - target
        events = profiles(prices[name][:, :, 3] if name in prices else np.exp(c / 1e4))
        series = dict(
            close=np.abs(diff),
            path=np.abs(path - q)[:, :-1],
            step=np.abs(np.diff(diff, axis=1)),
            eight=np.abs(diff[:, 8:] - diff[:, :-8]),
        )
        if name in prices:
            series["four"] = (np.abs(prices[name] - actual) / actual).mean(-1) * 1e4
        errors[name] = {k: x.mean(1) for k, x in series.items()}
        out = {}
        for lo, hi in BANDS:
            start, stop = 512 - hi, 512 - lo
            part = {}
            for k, x in series.items():
                lag = 1 if k == "step" else 8 if k == "eight" else 0
                part[k] = float(x[:, max(0, start - lag) : stop - lag].mean())
            region = np.s_[:, :, start:stop]
            matched, expectation = location(true_turn, events, start, stop)
            hits = int(matched.sum())
            if (lo, hi) == (0, 512):
                localization[name] = block_delta(matched - expectation, blocks)
            calls = int(events[region].sum())
            count = int(true_turn[region].sum())
            part.update(
                expected_hits=float(expectation.sum()),
                excess_per_window=float((matched - expectation).mean()),
                true_turns=count,
                calls=calls,
                hits=hits,
                precision=hits / calls if calls else None,
                recall=hits / count if count else None,
                f1=2 * hits / (count + calls) if count + calls else None,
            )
            out[f"{lo}-{hi - 1}"] = part
        reports[name] = out
    errors["line"] = {"path": np.abs(q[:, :-1]).mean(1)}
    errors["flat"] = {
        "step": np.abs(np.diff(target, axis=1)).mean(1),
        "eight": np.abs(target[:, 8:] - target[:, :-8]).mean(1),
    }
    for k in ("single", "full", "linear"):
        if k not in vals:
            continue
        errors[k + "_reversed"] = {
            "path": np.abs(bridge(vals[k])[:, -2::-1] - q[:, :-1]).mean(1)
        }
    pairs = {}
    for a, b in [
        ("single", "line"),
        ("single", "single_reversed"),
        ("single", "wrong"),
        ("single", "compact"),
        ("single", "flat"),
        ("full", "line"),
        ("full", "full_reversed"),
        ("full", "full_wrong"),
        ("full", "single"),
        ("full", "flat"),
        ("linear", "initial"),
        ("linear", "line"),
        ("linear", "linear_reversed"),
        ("linear", "single"),
        ("linear", "flat"),
    ]:
        if a not in errors:
            continue
        pairs[a + "_vs_" + b] = {
            k: paired_gain(errors[b][k], x, blocks)
            for k, x in errors[a].items()
            if k in errors[b]
        }

    def passes(name, rivals):
        return all(pairs[name + "_vs_" + r]["path"]["clear"] for r in rivals)

    flags = {}
    for k, rival in (
        ("single", "wrong"),
        ("full", "full_wrong"),
        ("linear", "initial"),
    ):
        if k not in vals:
            continue
        flags[k + "_path"] = passes(k, ["line", k + "_reversed", rival])
        flags[k + "_step"] = pairs[k + "_vs_flat"]["step"]["clear"]
    flags["local_help"] = flags["full_path"] and passes("full", ["single"])
    if "linear" in vals:
        flags["other_readout"] = flags["linear_path"] and passes("linear", ["single"])
    flags["beats_compact"] = flags["single_path"] and passes("single", ["compact"])
    return dict(
        windows=len(actual),
        blocks=len(np.unique(blocks)),
        coverage_ok=bool(len(np.unique(blocks)) >= DESIGN["min_blocks"]),
        measurements=reports,
        excess_turn_hits_per_window=localization,
        pairs=pairs,
        signals=flags,
    ), errors


def train_labels(market, addr):
    idx = np.sort(
        np.random.default_rng(CFG["ridge_seed"]).choice(
            len(addr), CFG["ridge_windows"], replace=False
        )
    )
    rows = addr[idx]
    x = np.stack([market.get(a, 512)["value"][:, :4] for a in rows])
    return idx, closes(x)


def read_panel(dest, per, market, locked):
    with np.load(dest / f"prices-{per}.npz", allow_pickle=False) as f:
        mask = np.array(locked["inside"], bool)
        for k, expected in [
            ("whole_block", mask),
            ("addresses", locked["addresses"]),
            ("market_block", locked["blocks"]),
            ("match", [a or [-1, -1] for a in locked["donors"]]),
        ]:
            if not np.array_equal(f[k], expected):
                raise ValueError("Changed price panel " + k)
        a = f["addresses"][mask]
        actual = f["true"][mask]
        check = np.stack([market.get(i, 512)["value"][:, :4] for i in a])
        if not np.array_equal(actual, check):
            raise ValueError("Changed price truth")
        state = f["embedding"][mask]
        if (
            state.shape != (len(a), 32, 256)
            or state.dtype != np.float16
            or not np.isfinite(state).all()
        ):
            raise ValueError("Bad price state")
        prices = {
            k: f[j][mask]
            for k, j in [
                ("single", "single"),
                ("full", "prediction"),
                ("wrong", "single_wrong"),
                ("full_wrong", "shuffle"),
            ]
        }
        prices["compact"] = expand(compact(actual), actual[:, 0, 0])
        return actual, state[:, -1].copy(), prices, f["market_block"][mask], mask


def render(summary):
    lines = [
        "# 单行究竟保留了什么",
        "",
        "以下只看 1 分钟配对开发窗。先减去各自首开到末收的直线，再比较中间 511 个位置。路径和相邻变化的误差都用对数基点，越小越好。转折按原位置、原方向计数。",
        "",
        "| 训练 | 读法 | 中间路径误差 | 相邻变化误差 | 同位命中 / 实际 / 报出 / 随机预计命中 |",
        "|---|---|---:|---:|---:|",
    ]
    names = {
        "single": "一行",
        "full": "32 行",
        "linear": "一行线性读",
        "initial": "初值线性读",
        "wrong": "错配单行",
        "compact": "等字节余弦",
    }
    for run, periods in summary["runs"].items():
        for k, label in names.items():
            a = periods["1"]["measurements"][k]["0-511"]
            lines.append(
                f"| {run} | {label} | {a['path']:.3f} | {a['step']:.3f} | {a['hits']} / {a['true_turns']} / {a['calls']} / {a['expected_hits']:.1f} |"
            )
    lines.extend(
        [
            "",
            "## 两个种子共同支持的范围",
            "",
            "“有”要求两种子分别达到事前条件。“未定”包括没有同时过线，不能解释为信息不存在。下表只用于定位，不更改过程问题的判决。",
            "",
            "| 证据 | rank | event |",
            "|---|---|---|",
        ]
    )
    for k, title in [
        ("single_path", "单行能定位中间路径"),
        ("full_path", "32 行能定位中间路径"),
        ("linear_path", "单行线性读取优于未训练且通过路径对照"),
        ("other_readout", "换成线性读取还能改善单行路径"),
        ("local_help", "加入局部行改善中间路径"),
        ("beats_compact", "单行路径优于本次等字节对照"),
        ("single_step", "单行相邻变化优于零涨跌"),
        ("full_step", "32 行相邻变化优于零涨跌"),
    ]:
        lines.append(
            "| "
            + title
            + " | "
            + " | ".join(
                "有" if summary["one_minute"][a][k] else "未定" for a in DESIGN["arms"]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## 距离当前越远，路径还剩多少",
            "",
            "单元格为一行 / 32 行的路径误差。距今 0 为最后一根，其去趋势残差恒为零，已排除。",
            "",
            "| 距今根数 | " + " | ".join(summary["runs"]) + " |",
            "|---|" + "---:|" * len(summary["runs"]),
        ]
    )
    for lo, hi in BANDS[1:]:
        tag = f"{lo}-{hi - 1}"
        lines.append(
            f"| {tag} | "
            + " | ".join(
                " / ".join(
                    f"{v['1']['measurements'][k][tag]['path']:.2f}"
                    for k in ("single", "full")
                )
                for v in summary["runs"].values()
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "再查 single-row.json 中的配对区间、分周期误差和峰谷误报。语义复用另看 decision.json 和 same-window.md。",
        ]
    )
    return "\n".join(lines) + "\n"


def finish(work, market, train_addr, inputs):
    lock = json.loads((ROOT / "configs/panels.json").read_text())
    if lock["catalog"] != market.receipt:
        raise ValueError("Panel identity mismatch")
    idx, y = train_labels(market, train_addr)
    data = {"train_addr": train_addr[idx]}
    summary = dict(
        role="single_row_diagnostic_only", inputs=inputs, runs={}, one_minute={}
    )
    results = {}
    for name in inputs["runs"]:
        dest = work / name / "dev"
        run = {}
        for per in map(str, DESIGN["periods"]):
            locked = lock["development"][per]
            actual, state, prices, blocks, mask = read_panel(dest, per, market, locked)
            extra = {}
            if per == "1":
                with (
                    np.load(dest / "initial-price.npz", allow_pickle=False) as init,
                    np.load(dest / "train-vectors.npz", allow_pickle=False) as f,
                ):
                    if not np.array_equal(
                        init["addr"], locked["addresses"]
                    ) or not np.array_equal(f["addr"], train_addr):
                        raise ValueError("Misaligned linear controls")
                    extra["linear"] = ridge_close(f["whole"][idx], state, y)
                    extra["initial"] = ridge_close(
                        f["initial_512"][idx], init["root"][mask], y
                    )
                    for k, c in extra.items():
                        data[name + "_" + k] = c
            data["addr_" + per] = np.array(locked["addresses"])[mask]
            data["block_" + per] = blocks
            run[per], errors = compare(actual, prices, extra, blocks)
            if per == "1":
                results[name] = errors
            for k, metrics in errors.items():
                for metric, values in metrics.items():
                    data[f"{name}_{per}_{k}_{metric}"] = values
        summary["runs"][name] = run
    for arm in DESIGN["arms"]:
        flags = [summary["runs"][f"{arm}-{s}"]["1"]["signals"] for s in DESIGN["seeds"]]
        summary["one_minute"][arm] = {k: all(f[k] for f in flags) for k in flags[0]}
    summary["event_vs_rank"] = {
        str(s): {
            k: {
                metric: paired_gain(results[f"rank-{s}"][k][metric], v, data["block_1"])
                for metric, v in results[f"event-{s}"][k].items()
            }
            for k in ("single", "linear", "full")
        }
        for s in DESIGN["seeds"]
    }
    with atomic(work / FILES[1]) as tmp, tmp.open("wb") as stream:
        np.savez_compressed(stream, **data)
    with np.load(work / FILES[1], allow_pickle=False) as saved:
        if set(saved.files) != set(data) or any(
            not np.array_equal(v, saved[k]) for k, v in data.items()
        ):
            raise ValueError("Single-row review replay failed")
    with atomic(work / FILES[2]) as tmp:
        tmp.write_text(render(summary))
    summary["files"] = {k: sha(work / k) for k in FILES[1:]}
    save_json(work / FILES[0], summary)
    print(
        "Single 512-bar row versus full memory, same windows:",
        summary["one_minute"],
        flush=True,
    )
    return FILES
