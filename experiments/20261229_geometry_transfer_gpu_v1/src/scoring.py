"""Truth is computed only after unconditional development scores have been persisted."""

import numpy as np
from .identity import CFG
from .trace import LAYERS, COLS
from .effects import EDITS, METRICS

CONTROL = (
    "chance",
    "early",
    "late",
    "sum",
    "placebo",
    "dephase",
    "zero_joint",
    "raw_sum",
    "raw_supply",
    "raw_target",
    "product_rule",
    "body",
    "close",
    "mean_price",
)


def support(block):
    size = np.unique(block, return_counts=True)[1]
    return float(size.sum() ** 2 / (size @ size)) if len(block) else 0.0


def summary(x):
    t = x[np.isfinite(x)]
    return dict(
        n=int(t.size),
        missing=int(x.size - t.size),
        mean=float(t.mean()) if t.size else None,
        median=float(np.median(t)) if t.size else None,
    )


def section(v, n, side):
    j = 512 - n // 2
    x = side * v[:, :, 1 if side == 1 else 2]
    return x[:, j - 8 : j], x[:, -8:]


def baseline(q, n, side):
    j = 512 - n // 2
    a, b = section(q, n, side)

    def ratio(x, y):
        return side * (np.log(y.mean(1)) - np.log(x.mean(1)))

    body = q[:, :, [0, 3]].mean(2)
    return dict(
        body=ratio(body[:, j - 8 : j], body[:, -8:]),
        close=side * np.log(q[:, -1, 3] / q[:, j - 1, 3]),
        mean_price=ratio(side * a, side * b),
        product_rule=(side * np.log(side * b.max(1) / q[:, 0, 0]))
        * (side * np.log(side * a.max(1) / q[:, 0, 0])),
    )


def questions(panel, n, side):
    q = panel.price
    a, b = section(q, n, side)
    y = np.sign(b.max(1) - a.max(1))
    j = 512 - n // 2
    # Fixed strata. No selected example depends on any model output.
    trend = np.sign(q[:, -1, 3] - q[:, -n, 0])
    body = np.sign(
        q[:, -8:, [0, 3]].sum((1, 2)).round(4)
        - q[:, j - 8 : j, [0, 3]].sum((1, 2)).round(4)
    )
    return y, trend, body


def make_pairs(y, trend, body, product, blocks, hard):
    cells = {}
    for i in np.random.default_rng(CFG["seed"]).permutation(len(y)):
        if y[i] == 0:
            continue
        key = (
            (product[i], blocks[i], trend[i], body[i])
            if hard
            else (product[i], blocks[i])
        )
        cells.setdefault(key, ([], []))[int(y[i] < 0)].append(i)
    ix = np.array(
        [row for a, b in cells.values() for row in zip(a, b)], dtype=int
    ).reshape(-1, 2)
    pos, neg = ix.T
    assert (
        np.unique(ix).size == ix.size and (y[pos] == 1).all() and (y[neg] == -1).all()
    )
    assert (product[pos] == product[neg]).all() and (blocks[pos] == blocks[neg]).all()
    if hard:
        assert (trend[pos] == trend[neg]).all() and (body[pos] == body[neg]).all()
    return ix


def rate(scores, pairs):
    a, b = pairs.T
    return (np.sign(scores[a] - scores[b]) + 1) / 2


def facts(panel, n, side, scores, trend, body):
    # A separate test for each physical fact. Earlier queries point DOWN
    # the early extreme; later queries point UP the late extreme.
    x, y = section(panel.price, n, side)
    result = {}
    for key, region, orientation in (("early", x, -1), ("late", y, 1)):
        # Compare local extreme levels relative to each window's first open.
        level = side * np.log(side * region.max(1) / panel.price[:, 0, 0])
        groups = {}
        for i in np.random.default_rng(CFG["seed"] + 2).permutation(len(x)):
            group = (panel.product[i], panel.blocks[i], trend[i], body[i])
            groups.setdefault(group, []).append(i)
        pairs = np.array(
            [(a, b) for v in groups.values() for a, b in zip(v[::2], v[1::2])],
            dtype=int,
        ).reshape(-1, 2)
        first, second = pairs.T
        change = level[first] - level[second]
        sel = change != 0
        order = pairs.copy()
        order[change < 0] = pairs[change < 0, ::-1]
        order = order[sel]
        result[key] = dict(
            count=len(order),
            ties=int((~sel).sum()),
            rates={
                prefix + key: summary(rate(orientation * scores[prefix + key], order))
                for prefix in ("", "raw_", "zero_")
            },
        )
    return result


def natural(panel, n, side, scores):
    y, trend, body = questions(panel, n, side)
    assert all(v.shape == y.shape and np.isfinite(v).all() for v in scores.values())
    assert not set(scores).intersection({"body", "close", "mean_price", "chance"})
    s = {**scores, **baseline(panel.price, n, side), "chance": np.zeros(len(y))}
    out = dict(unedited=len(y), ties=int((y == 0).sum()))
    out["single_facts"] = facts(panel, n, side, scores, trend, body)
    details = dict(answer=y)
    for hard in (False, True):
        key = "hard" if hard else "ordinary"
        ix = make_pairs(y, trend, body, panel.product, panel.blocks, hard)
        details[key] = ix
        idx = ix[:, 0]
        held = panel.held[idx]
        val = {m: rate(v, ix) for m, v in s.items()}
        out[key] = dict(
            pairs=len(ix),
            blocked_matching=hard,
            effective_blocks=support(panel.blocks[idx]),
            products=int(len(np.unique(panel.product[idx]))),
            summary={m: summary(v) for m, v in val.items()},
            by_product={
                str(p): summary(val["joint"][panel.product[idx] == p])
                for p in np.unique(panel.product[idx])
            },
            separate={m: summary(v[held]) for m, v in val.items()},
            other={m: summary(v[~held]) for m, v in val.items()},
        )
    return out, details, (panel.blocks[idx], val)


def compare(cases, blocks):
    """One primary macro over the six questions. Resample market blocks synchronously."""
    if len(cases) != 6:
        raise ValueError("incomplete cells")
    unique = np.unique(blocks)
    columns = ["joint", *CONTROL]
    counts = np.zeros((len(unique), 6))
    total = np.zeros((len(unique), 6, len(columns)))
    for k, (t, scores) in enumerate(cases):
        assert np.isin(t, unique).all()
        ids = np.searchsorted(unique, t)
        counts[:, k] = np.bincount(ids, minlength=len(unique))
        for j, m in enumerate(columns):
            total[:, k, j] = np.bincount(ids, weights=scores[m], minlength=len(unique))
    if not all(counts.sum(0) > 0):
        return dict(status="insufficient", passed=False)
    avg = total.sum(0) / counts.sum(0)[:, None]
    rng = np.random.default_rng(CFG["seed"] + 1)
    res = rng.multinomial(
        len(unique), np.ones(len(unique)) / len(unique), size=CFG["draws"]
    )
    sizes = res @ counts
    if (sizes == 0).any():
        return dict(status="empty_bootstrap_cell", passed=False)
    means = (
        (res @ total.reshape(len(unique), -1)).reshape(len(res), 6, -1)
        / sizes[:, :, None]
    ).mean(1)
    accuracy = avg.mean(0)
    diff = accuracy[0] - accuracy[1:]
    alpha = 0.05 / (2 * len(CONTROL))
    lo = np.quantile(means[:, 0:1] - means[:, 1:], alpha, axis=0)
    enough = all(len(t) >= 60 and support(t) >= 16 for t, _ in cases)
    passed = bool(
        enough
        and accuracy[0] >= 0.55
        and (avg[:, 0] > 0.5).all()
        and (diff >= 0.02).all()
        and (lo > 0).all()
    )
    return dict(
        status="screen" if enough else "insufficient",
        passed=passed,
        macro=dict(zip(columns, accuracy.tolist(), strict=True)),
        gain=dict(zip(CONTROL, diff.tolist(), strict=True)),
        lower=dict(zip(CONTROL, lo.tolist(), strict=True)),
        one_sided_alpha=alpha,
    )


def mechanism(raw):
    out = {}
    for stage in ["source", "later"]:
        part = {}
        for model in ("trained", "zero"):
            key = f"{stage}_{model}"
            measures = raw[key + "_layers"]
            err = raw[key + "_linearity"]
            a, b = np.split(measures, 2)
            obj = dict(linearity_max=float(err.max()))
            for label, group in [("switch", a), ("null", b)]:
                norm = group[:, -2, 3]
                valid = group[:, -2, 6] > 0
                obj[label] = dict(
                    layers={
                        name: {
                            c: summary(group[:, k, j])
                            for j, c in enumerate(COLS)
                            if name != "content" or c != "outside_fraction"
                        }
                        for k, name in enumerate(LAYERS)
                    },
                    retention=summary((group[valid, -1, 3] / norm[valid]) ** 2),
                    unresolved_hidden=int((~valid).sum()),
                )
            obj["paired_ratio_gain"] = {
                name: summary(a[:, k, 4] - b[:, k, 4]) for k, name in enumerate(LAYERS)
            }
            part[model] = obj
        out[stage] = part
    for k in ("trained", "zero"):
        out[k + "_independent_alignment"] = {
            m: summary(raw[k + "_" + m])
            for m in (
                "switch_alignment",
                "null_alignment",
                "single_early",
                "single_late",
            )
        }
    contrast = {
        k: raw[k + "_switch_alignment"] - raw[k + "_null_alignment"]
        for k in ("trained", "zero")
    }
    contrast["advantage"] = contrast["trained"] - contrast["zero"]
    out["selectivity"] = {k: summary(v) for k, v in contrast.items()}
    out["weak_references"] = {
        k: summary(v) for k, v in raw.items() if k.startswith("weak_")
    }
    effects = raw["effects"]
    out["decoder"] = {}
    for label, e in zip(("switch", "null"), np.split(effects, 2), strict=True):
        table = {}
        for i, name in enumerate(EDITS):
            row = {m: summary(e[:, i, :, j]) for j, m in enumerate(METRICS)}
            row["paired_with_clean"] = {
                m: summary(e[:, i, :, j] - e[:, 0, :, j])
                for j, m in enumerate(METRICS)
                if m
                in (
                    "price_mae_bp",
                    "joint_tick",
                    "spill_bp",
                    "gap_bp",
                    "excess_bp",
                    "early_bp",
                    "late_bp",
                    "donor_bp",
                )
            }
            row["corners"] = {
                m: [summary(v) for v in (e[:, i, :, j] - e[:, 0, :, j]).T]
                for j, m in enumerate(METRICS)
                if m in ("gap_bp", "excess_bp")
            }
            table[name] = row
        out["decoder"][label] = table
    return out
