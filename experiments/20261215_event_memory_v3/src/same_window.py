"""Supplement only: two frozen representations, identical last-64 questions and labels.
No model or optimizer is loaded by this module. No changes to primary decisions.
"""

import hashlib
import json
from pathlib import Path
import numpy as np
from .common import DESIGN as D, ROOT, atomic, save_json, sha
from .challenges import QUESTIONS, challenge, reference_features
from .transfer import ba, hits, nested, compare, standardize, ridge
from .panel import panel, coverage

ARMS = ("rank", "event")
SCALES = ("suffix", "whole")
REFERENCES = ("raw", "shortcut", "facts", "proxy")
SPLITS = ("train", "development")
FILES = ("same-window.json", "same-window.npz", "same-window.md")


def read(path):
    return json.loads(path.read_text())


def switches(prices):
    """Return exact counts and an independent mask of changes at each bar.
    The first non-neutral side is not a switch. Bar 64 fixes the chord only.
    """
    if (
        prices.ndim != 3
        or prices.shape[1:] != (64, 4)
        or not np.isfinite(prices).all()
        or (prices <= 0).any()
    ):
        raise ValueError("Invalid 64-bar price panel")
    p = np.log(prices.astype("f8"))
    spread = p[:, :, 1].max(1) - p[:, :, 2].min(1)
    start = p[:, :1, 0]
    chord = start + np.arange(1, 64)[None, :] * (p[:, -1:, 3] - start) / 64
    residual = (
        (p[:, :63, 3] - chord) / np.where(spread > 0, spread, 1)[:, None]
    ).round(9)
    hi = residual.max(1)
    lo = residual.min(1)
    ok = (spread > 0) & (hi >= 0.1) & (lo <= -0.1)
    out = np.zeros((len(p), 63), dtype=bool)
    last = np.zeros(len(p), dtype=np.int8)
    for i, x in enumerate(residual.T):
        side = (x >= 0.35 * hi).astype(np.int8) - (x <= 0.35 * lo).astype(np.int8)
        out[:, i] = ok & (last != 0) & (side != 0) & (last != side)
        last = np.where(side != 0, side, last)
    return np.where(ok, out.sum(1), -1), out


def count_fit(a, b, y):
    # Same selected 1,024 rows and regularization as the frozen classifier.
    # Center the count to give the unpenalized intercept its TRAIN-only mean.
    n = len(y)
    if n != 1024 or len(a) != n or (y < 0).any():
        raise ValueError("Count bank")
    x, t = standardize(a.astype("f8"), b.astype("f8"))
    base = y.mean(axis=0)
    w = np.linalg.solve(x.T @ x + (0.01 * n) * np.eye(x.shape[1]), x.T @ (y - base))
    pred = t @ w + base
    if not np.isfinite(pred).all():
        raise ValueError("Nonfinite count readout")
    return pred


def count_gain(x, ref, truth, blocks):
    """Positive = lower MAE for x. Resample whole market blocks jointly."""
    d = np.abs(ref - truth) - np.abs(x - truth)
    return block_delta(d, blocks)


def block_delta(d, blocks):
    group, ix = np.unique(blocks, return_inverse=True)
    n = len(group)
    out = dict(gain=float(d.mean()), support=False, blocks=n)
    if n < D["min_blocks"]:
        return out
    w = np.random.default_rng(675).multinomial(
        n, [1 / n] * n, size=D["bootstrap_draws"]
    )
    vals = (w @ np.bincount(ix, weights=d)) / (w @ np.bincount(ix))
    return dict(
        out,
        support=True,
        lower95=float(np.quantile(vals, 0.025)),
        upper95=float(np.quantile(vals, 0.975)),
    )


def count_scores(x, y, binary):
    # No clipping or rounding of the main metric. A half-credit tie in the
    # binary task is excluded from the conditional exact-count diagnostic.
    correct = binary == (y >= 3)
    exact = np.rint(x) == y
    return dict(
        mae=float(np.abs(x - y).mean()),
        bias=float((x - y).mean()),
        rounded_exact=float(exact.mean()),
        binary_correct=int(correct.sum()),
        exact_and_binary_correct=int((correct & exact).sum()),
        rounded_exact_given_binary_correct=float(exact[correct].mean())
        if correct.any()
        else None,
        mae_at_least_five=float(np.abs(x - y)[y >= 5].mean())
        if (y >= 5).any()
        else None,
    )


def cases(train, dev, expected):
    """Build the same original three supports. Observable inputs to a probe are always vectors only."""
    raw = [v["ohlc"] for v in (train, dev)]
    labels = [challenge(x) for x in raw]
    counts = [switches(x) for x in raw]
    for side, split in enumerate(SPLITS):
        n = counts[side][0]
        if not np.array_equal(labels[side]["recurrence"], np.where(n < 0, -1, n >= 3)):
            raise ValueError("Count and binary recurrence disagree")
        for name in QUESTIONS:
            label = labels[side][name]
            if (
                hashlib.sha256(label.astype("<i8").tobytes()).hexdigest()
                != expected[split]["64_" + name]["sha256"]
            ):
                raise ValueError("Label hash changed")
    for name in QUESTIONS:
        a, b = (v[name] for v in labels)
        good = np.flatnonzero(a >= 0)
        fit = good[nested(a[good])]
        ids = np.flatnonzero(b >= 0)
        if len(np.unique(b[ids])) < 2:
            raise ValueError("Missing frozen evaluation class")
        c = dict(
            name=name,
            fit=fit,
            ids=ids,
            bank=train["addr"][fit],
            query=dev["addr"][ids],
            y=a[fit],
            target=b[ids],
            blocks=dev["block"][ids],
        )
        if name == "recurrence":
            c.update(
                train_count=counts[0][0][fit],
                count=counts[1][0][ids],
                train_centers=counts[0][1][fit],
                centers=counts[1][1][ids],
            )
        yield c


def locate(scores, truth):
    # Bar 1 cannot be a side change. Bar 64 is the endpoint. Ask for one
    # position only; the true number of changes never sets a prediction budget.
    if (
        truth.shape != scores.shape
        or scores.shape[1] != 63
        or truth[:, 0].any()
        or not truth.any(axis=1).all()
    ):
        raise ValueError("Invalid switch evidence")
    winners = scores[:, 1:] == scores[:, 1:].max(1, keepdims=True)
    hit = (winners & truth[:, 1:]).sum(1) / winners.sum(1)
    return hit, np.packbits(winners, axis=1)


def score_question(c, features):
    """One target and support, different inputs. Never fit on a development row."""
    binary = {}
    numeric = {}
    places = {}
    for k, (a, b) in features.items():
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError("Invalid features")
        binary[k] = ridge(a, b, c["y"], np.arange(1024), 1024)
        if "count" in c:
            targets = np.column_stack((c["train_count"], c["train_centers"]))
            pred = count_fit(a, b, targets)
            np.testing.assert_allclose(
                pred[:, 0], pred[:, 1:].sum(1), atol=1e-7, rtol=1e-7
            )
            numeric[k] = pred[:, 0]
            places[k] = locate(pred[:, 1:], c["centers"])
    if "count" in c:
        numeric["median"] = np.full(len(c["count"]), np.median(c["train_count"]))
        prior = np.broadcast_to(c["train_centers"].mean(0), c["centers"].shape)
        places["prior"] = locate(prior, c["centers"])
    return binary, numeric, places


def summarize(c, binary, numeric, places):
    labels = c["target"]
    blocks = c["blocks"]
    out = dict(
        windows=len(labels),
        classes=np.bincount(labels, minlength=2).tolist(),
        blocks=len(np.unique(blocks)),
        balanced_accuracy={k: ba(hits(x, labels), labels) for k, x in binary.items()},
        comparisons={},
    )
    if numeric:
        y = c["count"]
        out["count"] = {
            k: count_scores(x, y, binary[k])
            if k != "median"
            else dict(mae=float(np.abs(x - y).mean()), constant=float(x[0]))
            for k, x in numeric.items()
        }
        out["location_hit"] = {k: float(hit.mean()) for k, (hit, _) in places.items()}
        out["location_hit"]["uniform"] = float(y.mean() / 62)
        out["at_least_five"] = int((y >= 5).sum())

    def pair(k, j):
        comp = {"accuracy": compare(binary[k], binary[j], labels, blocks)}
        if numeric:
            comp["location_gain"] = block_delta(places[k][0] - places[j][0], blocks)
            comp["mae_saved"] = count_gain(numeric[k], numeric[j], y, blocks)
        out["comparisons"][k + "_vs_" + j] = comp

    for arm in ARMS:
        pair(arm + "_whole", arm + "_suffix")
        for scale in SCALES:
            key = arm + "_" + scale
            pair(key, "initial_" + scale)
            for ref in REFERENCES:
                pair(key, ref)
            if numeric:
                out["comparisons"][key + "_vs_prior"] = {
                    "location_gain": block_delta(
                        places[key][0] - places["prior"][0], blocks
                    )
                }
                out["comparisons"][key + "_vs_median"] = {
                    "mae_saved": count_gain(numeric[key], numeric["median"], y, blocks)
                }
    for scale in SCALES:
        pair("event_" + scale, "rank_" + scale)
    return out


def load_vectors(path, ids):
    out = {}
    with np.load(path, allow_pickle=False) as f:
        if not np.array_equal(f["addr"], ids):
            raise ValueError("Misaligned vector address")
        for role, k in [
            ("suffix", "vector"),
            ("whole", "whole"),
            ("initial_suffix", "initial_64"),
            ("initial_whole", "initial_512"),
        ]:
            a = f[k]
            if (
                a.shape != (len(ids), 256)
                or a.dtype != np.float16
                or not np.isfinite(a).all()
            ):
                raise ValueError("Invalid stored vector")
            out[role] = a[:, :192].copy()
    return out


def load_seed(work, seed, panels):
    vectors = {}
    original = {}
    for arm in ARMS:
        folder = work / f"{arm}-{seed}" / "dev"
        for split, p in zip(SPLITS, panels, strict=True):
            arr = load_vectors(folder / (split + "-vectors.npz"), p["addr"])
            for key, x in arr.items():
                name = key if key.startswith("initial") else arm + "_" + key
                if name in vectors and split in vectors[name]:
                    if not np.array_equal(vectors[name][split], x):
                        raise ValueError(
                            "Different initial representations within seed"
                        )
                else:
                    vectors.setdefault(name, {})[split] = x
        with np.load(folder / "answers.npz", allow_pickle=False) as f:
            original[arm] = {key: f[key] for key in f.files if key.startswith("64_")}
    return vectors, original


def verify_overlap(c, binary, original):
    # Independently reproduce the served 64-bar probe, reference and untrained results.
    for arm in ARMS:
        old = original[arm]
        for key, x in dict(
            query=c["query"],
            bank=c["bank"],
            block=c["blocks"],
            label=c["target"],
            prediction=binary[arm + "_suffix"],
            initial=binary["initial_suffix"],
            **{k: binary[k] for k in REFERENCES},
        ).items():
            if not np.array_equal(old["64_" + c["name"] + "_" + key], x):
                raise ValueError(f"Original 64-bar mismatch {arm} {c['name']} {key}")


def compute(work, train, dev, expected):
    rows = {str(s): {} for s in D["seeds"]}
    answers = {}
    for c in cases(train, dev, expected):
        name = c["name"]
        for key in (
            "bank",
            "query",
            "blocks",
            "target",
            "y",
            "count",
            "train_count",
            "train_centers",
            "centers",
        ):
            if key in c:
                answers[name + "_" + key] = c[key]
        for k in ("product", "start", "end"):
            answers[name + "_" + k] = dev[k][c["ids"]]
        a = reference_features(train["ohlc"], 64, c["fit"])
        b = reference_features(dev["ohlc"], 64, c["ids"])
        for seed in D["seeds"]:
            bank, orig = load_seed(work, seed, (train, dev))
            inputs = {
                key: (
                    v["train"][c["fit"]].astype("f8"),
                    v["development"][c["ids"]].astype("f8"),
                )
                for key, v in bank.items()
            }
            inputs.update({k: (a[k], b[k]) for k in REFERENCES})
            binary, numeric, places = score_question(c, inputs)
            verify_overlap(c, binary, orig)
            rows[str(seed)][name] = summarize(c, binary, numeric, places)
            for key, (hit, top) in places.items():
                answers[f"{name}_{seed}_top_{key}"] = top
                answers[f"{name}_{seed}_location_{key}"] = hit
            for kind, values in [("flag", binary), ("estimate", numeric)]:
                for key, x in values.items():
                    answers[f"{name}_{seed}_{kind}_{key}"] = x
            del bank, inputs, orig
    return rows, answers


def digest_inputs(work, version, market_hash):
    """Verify saved outputs before CPU-only scoring. No checkpoint deserialization."""
    plan = read(work / "plan.json")
    h = sha(work / "plan.json")
    if (
        read(work / "plan-receipt.json")["sha256"] != h
        or plan["identity"]["release"] != version
        or plan["identity"]["catalog"] != market_hash
        or plan["steps"] != D["updates"]
        or plan["arms"] != D["arms"]
        or plan["seeds"] != D["seeds"]
    ):
        raise ValueError("Unrecognized plan")
    inputs = {"plan": h, "catalog": market_hash, "release": version, "runs": {}}
    for seed in D["seeds"]:
        for arm in D["arms"]:
            name = f"{arm}-{seed}"
            d = work / name
            mark = read(d / "complete.json")
            rec = read(d / "latest.json")
            archive = work / "download" / (name + ".tar.gz")
            receipt = read(Path(str(archive) + ".json"))
            if (
                mark["identity"] != dict(seed=seed, arm=arm, plan=h)
                or rec["identity"] != mark["identity"]
                or mark["exposure"] != D["expected_exposure_sha256"]
                or rec["exposure"] != mark["exposure"]
                or rec["step"] != D["updates"]
                or receipt["checkpoint"] != rec["sha256"]
                or not receipt["clean_restore"]
                or receipt["sha256"] != mark["archive"]
                or sha(archive) != mark["archive"]
            ):
                raise ValueError("Run identity mismatch: " + name)
            for key in (
                "train-vectors.npz",
                "development-vectors.npz",
                "answers.npz",
                "metrics.json",
                "transfer.json",
            ):
                if key not in mark["reports"]:
                    raise ValueError("Missing " + key)
            for key, stamp in mark["reports"].items():
                if (
                    Path(key).name != key
                    or sha(d / "dev" / key) != stamp
                    or receipt["members"]["dev/" + key]["sha256"] != stamp
                ):
                    raise ValueError("Changed report: " + name + " " + key)
            for key in ("steps.jsonl", "latest.json", "diagnostics.json"):
                if sha(d / key) != receipt["members"]["run/" + key]["sha256"]:
                    raise ValueError("Changed run metadata")
            inputs["runs"][name] = {
                "archive": mark["archive"],
                "inputs": mark["reports"],
            }
    return inputs


def direction(rows, task, contrast, metric):
    # Interpret a descriptive interval in each seed separately. Never pool seeds.
    pair = [part[task]["comparisons"][contrast][metric] for part in rows.values()]
    if len(pair) != 2 or not all(d["support"] for d in pair):
        return "不足"
    if all(d["lower95"] > 0 for d in pair):
        return "前者高"
    if all(d["upper95"] < 0 for d in pair):
        return "后者高"
    return "未定"


def render(rows):
    lines = [
        "# 同一段最近 64 根，分别用两种向量回答",
        "",
        "开发区一分钟。近期行只看 64 根，整窗行看 512 根。两者只用 192 个形态数。前三个百分比为平衡准确率，换边误差为每窗绝对误差均值，单位为次。各题样本不同。",
        "",
        "这是补充诊断。正式判定仍见 decision.json。未训练行、人工参照和两个训练方法在同一批行情上比较。",
        "",
    ]
    lines.extend(
        [
            "## 两个种子的方向是否一致",
            "",
            "| 比较 | 先后 | 持续 | 反复 | 计数精度 | 换边定位 |",
            "|---|---|---|---|---|---|",
        ]
    )
    for contrast, label in [
        ("event_suffix_vs_rank_suffix", "近期行，过程与排序"),
        ("event_whole_vs_rank_whole", "整窗行，过程与排序"),
        ("event_whole_vs_event_suffix", "过程组，整窗与近期"),
        ("event_whole_vs_initial_whole", "整窗行，过程与初值"),
        ("event_whole_vs_proxy", "整窗行，过程与近期算术"),
        ("event_suffix_vs_proxy", "近期行，过程与近期算术"),
    ]:
        row = [
            label,
            *[direction(rows, t, contrast, "accuracy") for t in QUESTIONS],
            direction(rows, "recurrence", contrast, "mae_saved"),
            direction(rows, "recurrence", contrast, "location_gain"),
        ]
        lines.append("| " + " | ".join(row) + " |")
    lines.extend(
        [
            "",
            "“前者高”指两个种子的配对区间都支持前者更准，计数用误差更小表示。“未定”包括区间跨零和两种子方向不同，不代表相等。这里用描述区间，不替代主判的最小收益与多重比较门槛。",
            "",
        ]
    )
    for seed, part in rows.items():
        q = part["recurrence"]
        lines.extend(
            [
                f"## 种子 {seed}",
                "",
                "三题有效窗口数依次为 "
                + "、".join(str(part[t]["windows"]) for t in QUESTIONS)
                + "。",
                "",
                "| 读出来源 | 先后 | 持续 | 换边至少三次 | 换边误差 | 定位一根换边 | 分类答对时次数也对 |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        titles = {
            "rank_suffix": "排序 · 64",
            "rank_whole": "排序 · 512",
            "event_suffix": "过程 · 64",
            "event_whole": "过程 · 512",
            "initial_suffix": "未训练 · 64",
            "initial_whole": "未训练 · 512",
            "raw": "原四价",
            "shortcut": "简要统计",
            "facts": "结构事实",
            "proxy": "等宽算术",
        }
        for k, title in titles.items():
            a = q["count"][k]
            row = [
                title,
                *[format(part[t]["balanced_accuracy"][k], ".2%") for t in QUESTIONS],
                format(a["mae"], ".3f"),
                format(q["location_hit"][k], ".2%"),
                str(a["exact_and_binary_correct"]) + " / " + str(a["binary_correct"]),
            ]
            lines.append("| " + " | ".join(row) + " |")
        lines.extend(
            [
                "",
                f"定位只猜第 2 至 63 根中的一个位置。均匀猜测命中 {q['location_hit']['uniform']:.2%}，按训练位置频率选取命中 {q['location_hit']['prior']:.2%}。并列均分。",
                "",
                f"仅报训练样本中位数，换边误差 {q['count']['median']['mae']:.3f} 次。连续估计直接计误差，只有最后一列将预测取最近整数，半数取偶。分类平局不计入最后一列。",
                "",
                "| 同组比较 | 先后差 | 持续差 | 反复差 | 减少的计数误差 | 定位差 |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )

        def cell(v, factor):
            if not v["support"]:
                return "样本不足"
            return f"{factor * v['gain']:+.2f} [{factor * v['lower95']:+.2f}, {factor * v['upper95']:+.2f}]"

        for key, title in [
            ("event_whole_vs_event_suffix", "过程 512 减 64"),
            ("rank_whole_vs_rank_suffix", "排序 512 减 64"),
            ("event_suffix_vs_rank_suffix", "64 过程比排序"),
            ("event_whole_vs_rank_whole", "512 过程比排序"),
        ]:
            output = [
                title,
                *[
                    cell(part[t]["comparisons"][key]["accuracy"], 100)
                    for t in QUESTIONS
                ],
                cell(q["comparisons"][key]["mae_saved"], 1),
                cell(q["comparisons"][key]["location_gain"], 100),
            ]
            lines.append("| " + " | ".join(output) + " |")
        lines.extend(
            [
                "",
                "正值有利于前者。分类与定位差按百分点，计数误差减少按次。方括号为市场时间块配对重抽的 95% 描述区间。区间跨零时，方向不确定。",
                "",
            ]
        )
    lines.extend(
        [
            "## 解释范围",
            "",
            "先看同一输入有没有超过未训练行与简单方法，再看整窗行对近期问题的损失。分类提高但计数误差没下降，只支持分辨门槛。整窗行答对近期题，也不能推断能定位更早的每根 K 线。",
        ]
    )
    return "\n".join(lines) + "\n"


def write(work, inputs, rows, data):
    path = work / FILES[1]
    with atomic(path) as tmp, tmp.open("wb") as stream:
        np.savez_compressed(stream, **data)
    with np.load(path, allow_pickle=False) as saved:
        if set(saved.files) != set(data) or any(
            not np.array_equal(x, saved[k]) for k, x in data.items()
        ):
            raise ValueError("Prediction replay failed")
    with atomic(work / FILES[2]) as tmp:
        tmp.write_text(render(rows))
    summary = dict(
        schema="babel.same_window.v1",
        role="diagnostic_only",
        inputs=inputs,
        files={k: sha(work / k) for k in FILES[1:]},
        seeds=rows,
    )
    save_json(work / FILES[0], summary)
    if read(work / FILES[0]) != summary:
        raise ValueError("Noncanonical JSON")
    return summary


def finish(work, market, version):
    from .diagnostics import paired_summary
    from .package import review

    inputs = digest_inputs(work, version, market.receipt)
    if market.receipt != read(ROOT / "configs/qualified.json")["catalog_sha256"]:
        raise ValueError("Unrecognized market cache")
    src = read(work / "source.json")
    if (
        src["catalog"] != market.receipt
        or src["release"] != version
        or src["questions"] != read(ROOT / "configs/challenges.json")
        or src["coverage"] != read(ROOT / "configs/support.json")["counts"]
    ):
        raise ValueError("Market receipt mismatch")
    names = list(inputs["runs"])
    results = {}
    semantics = {}
    original = {}
    for name in names:
        folder = work / name / "dev"
        results[name] = read(folder / "metrics.json")
        semantics[name] = read(folder / "transfer.json")
        with np.load(folder / "answers.npz", allow_pickle=False) as f:
            original[name] = dict(f)
    old = paired_summary(
        results, semantics, original, {n: D["expected_exposure_sha256"] for n in names}
    )
    if old != read(work / "decision.json"):
        raise ValueError("Changed formal decision")
    inputs["formal_decision"] = sha(work / "decision.json")
    del original
    panels = [panel(market, s) for s in SPLITS]
    for split, part in zip(SPLITS, panels, strict=True):
        if coverage(part) != src["coverage"][split]:
            raise ValueError("Unexpected panel")
    rows, data = compute(work, *panels, src["questions"])
    write(work, inputs, rows, data)
    from . import single

    more = single.finish(work, market, panels[0]["addr"], inputs)
    review(work, names, FILES + more)
    print(
        "Verified latest-64 questions from both scales, count errors and paired contrasts",
        flush=True,
    )
