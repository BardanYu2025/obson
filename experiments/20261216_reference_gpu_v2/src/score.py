"""All arms, controls and zero-step snapshots use these same readers and labels."""

from collections import defaultdict
import numpy as np
from .facts import entries, revision, structure
from .identity import CFG, SOURCE
from .data import offset_array, chunks, digest


def specialist(v):
    # 32 nested, right-aligned historical spans x two sides x four taught durations.
    # At the left edge, a run already in progress counts once if enough bars remain.
    start = 511 - np.minimum(np.arange(1, 33) * 16, 511)
    fields = []
    for side in [v[:, :-1] > v[:, -1:], v[:, :-1] < v[:, -1:]]:
        for n in CFG["scales"]:
            full = np.lib.stride_tricks.sliding_window_view(side, n, axis=1).all(2)
            prev = np.pad(side[:, : full.shape[1] - 1], ((0, 0), (1, 0)))
            marks = full & ~prev
            counts = marks[:, ::-1].cumsum(1)[:, ::-1]
            fields.append(counts[:, start] + (full[:, start] & prev[:, start]))
    return np.stack(fields, axis=2).reshape(len(v), 256).astype("f2").astype(float)


def questions(q, obs):
    a, b = q[:, :512, 3], q[:, 1:, 3]
    y = revision(a, b, 3)
    known = np.column_stack([revision(a, b, k) for k in CFG["scales"]])
    single = entries(b[:, :-1], b[:, -1], 3)

    aa, bb = specialist(a), specialist(b)
    c = obs[:, :, 3].astype(float)
    simple = (
        np.arcsinh((c - c[:, -1:]).reshape(len(c), 256, 2).mean(2))
        .astype("f2")
        .astype(float)
    )
    cheap, latest = np.split(simple, 2)
    return dict(
        y=y,
        counts=single,
        known=known,
        direction=np.sign(b[:, -1] - a[:, -1]),
        other=structure(b),
        price=latest,
        price_delta=latest - cheap,
        dedicated=bb,
        dedicated_delta=bb - aa,
    )


def hard_pairs(d):
    groups = defaultdict(lambda: [[], []])
    for idx in np.flatnonzero(d["y"]):
        key = (d["direction"][idx], *d["known"][idx])
        groups[key][int(d["y"][idx] > 0)].append(idx)
    return np.asarray(
        [pair for lo, hi in groups.values() for pair in zip(lo, hi)], dtype="<i8"
    ).reshape(-1, 2)


def subjects(sequence, bars):
    ix = offset_array(sequence)
    values = defaultdict(list)
    for quotes, (x, _, _) in chunks(bars, ix):
        for k, y in questions(quotes, x).items():
            values[k].append(y)
    result = {key: np.concatenate(v) for key, v in values.items()}
    result.update(
        product=np.array([q[0] for q in sequence]),
        block=np.array([q[1] for q in sequence]),
        offset=ix,
    )
    result["hard"] = hard_pairs(result)
    return result


def panel_cert(d, part, p):
    y = d["y"]
    stamp = digest(np.stack([d["offset"], d["block"], np.sign(y)], 1).astype("<i8"))
    ref = (
        SOURCE["calibration"][str(p)]
        if part == "calibration"
        else SOURCE["eligibility"][str(p)][part]
    )
    counts = {
        k: int((np.sign(y) == n).sum())
        for k, n in [("down", -1), ("same", 0), ("up", 1)]
    }
    if any(ref[k] != v for k, v in counts.items()):
        raise ValueError("counts")
    if part == "development" and stamp != ref["addresses_sha256"]:
        raise ValueError("addresses")
    if (
        part == "development"
        and p == 1
        and (
            len(d["hard"]) != SOURCE["hard"]
            or len(np.unique(d["block"])) != CFG["block_count"]
        )
    ):
        raise ValueError("hard cases or time blocks")
    for key, h in SOURCE["frames"][part + str(p)].items():
        if digest(d[key]) != h:
            raise ValueError(f"Frozen panel mismatch {part}/{p}/{key}")
    return dict(
        counts=counts,
        hard=len(d["hard"]),
        addresses=stamp,
        fields={k: digest(v) for k, v in d.items() if k != "product"},
    )


def regression(x, y, center):
    x = np.asarray(x, dtype=np.float64)
    a = x.mean(0) if center else np.zeros(x.shape[1])
    b = y.mean(0) if center else np.zeros(y.shape[1])
    scale = x.std(0, ddof=1)
    scale[scale < 1e-7] = 1.0
    z = (x - a) / scale
    w = (
        np.linalg.solve(
            z.T @ z + np.eye(x.shape[1]) * len(x) * CFG["ridge"], z.T @ (y - b)
        )
        / scale[:, None]
    )
    return np.vstack([w, b - a @ w])


def fit_readers(bank, methods):
    # Only calibration data are passed to this function.
    y = np.column_stack([bank["counts"], bank["other"]])
    fitted = {}
    for name in methods:
        fitted[name] = regression(bank[name], y, True)
        fitted[name + "_delta"] = regression(
            bank[name + "_delta"], bank["y"][:, None], False
        )
    fitted["known_delta"] = regression(bank["known"], bank["y"][:, None], False)
    return fitted


def macro(y, estimate):
    truth = np.sign(y).astype(int)
    guess = np.where(abs(estimate) >= CFG["cut"], np.sign(estimate), 0).astype(int)
    matrix = np.bincount((truth + 1) * 3 + guess + 1, minlength=9).reshape(3, 3)
    if matrix.sum(1).min() == 0:
        raise ValueError("unsupported class")
    return float((matrix.diagonal() / matrix.sum(1)).mean()), matrix, guess


def direction(y, x):
    return float(0.5 + 0.25 * (np.sign(x[y > 0]).mean() - np.sign(x[y < 0]).mean()))


def predict(fitted, panel, methods):
    def reg(key, x):
        a = fitted[key]
        return x @ a[:-1] + a[-1]

    columns = {}
    metrics = {}
    for key in [*methods, "wrong", "known"]:
        source = "current" if key == "wrong" else key
        if source == "known":
            result = reg("known_delta", panel["known"])[:, 0]
        else:
            result = reg(source + "_delta", panel[source + "_delta"])[:, 0]
            if key == "wrong":
                result = np.roll(result, len(result) // 2)
        if not np.isfinite(result).all():
            raise ArithmeticError("reader")
        columns[key + "_pred"] = result
        score, counts, _ = macro(panel["y"], result)
        lo, hi = panel["hard"].T
        m = dict(
            macro=score,
            confusion=counts.tolist(),
            direction=direction(panel["y"], result),
            hard=float(0.5 + 0.5 * np.sign(result[hi] - result[lo]).mean())
            if len(lo)
            else None,
            change_mae=float(abs(result - panel["y"]).mean()),
        )
        if source != "known":
            single = reg(source, panel[source])
            if key == "wrong":
                single = np.roll(single, len(result) // 2, axis=0)
            if not np.isfinite(single).all():
                raise ArithmeticError("single reader")
            columns[key + "_single"] = single
            m.update(
                single_mae=float(abs(single[:, 0] - panel["counts"]).mean()),
                order=direction(panel["other"][:, 0], single[:, 1]),
                longest=float(abs(panel["other"][:, 1] - single[:, 2]).mean()),
                reentry=float(abs(panel["other"][:, 2] - single[:, 3]).mean()),
            )
        metrics[key] = m
    return metrics, columns


def bootstrap(y, block, columns):
    groups, idx = np.unique(block, return_inverse=True)
    n = len(groups)
    if n != CFG["block_count"]:
        raise ValueError("blocks")
    draws = np.random.default_rng(CFG["draw_seed"]).multinomial(
        n, [1 / n] * n, size=CFG["draws"]
    )

    def aggregate(mask):
        return draws @ np.bincount(idx, weights=mask.astype(float), minlength=n)

    den = [aggregate(np.sign(y) == i) for i in (-1, 0, 1)]
    if min(a.min() for a in den) == 0:
        raise ValueError("class missing in resample")

    def curve(key):
        _, _, guess = macro(y, columns[key + "_pred"])
        return np.mean(
            [
                aggregate((guess == i) & (np.sign(y) == i)) / total
                for i, total in zip((-1, 0, 1), den, strict=True)
            ],
            axis=0,
        )

    target = curve("current")
    return {
        k: np.quantile(target - curve(k), [0.025, 0.975]).tolist()
        for k in ["first", "current_zero", "price", "dedicated"]
    }


def verdict(metrics, intervals, protection):
    d = metrics["current"]
    main = dict(
        min_macro=d["macro"] >= CFG["min_macro"],
        price=protection,
        wrong=abs(metrics["wrong"]["direction"] - 0.5) <= 0.05,
    )
    for k in ("first", "current_zero", "price"):
        main["delta_vs_" + k] = (
            d["macro"] - metrics[k]["macro"] >= CFG["min_gain"]
            and intervals[k][0] > 0.0
        )
    for k in ("current_zero", "price"):
        base = metrics[k]["single_mae"]
        main["single_vs_" + k] = (
            base > 0 and d["single_mae"] <= base * CFG["single_ratio"]
        )
    extra = dict(
        difficult=d["hard"] > CFG["hard_min"],
        dedicated=d["macro"] > metrics["dedicated"]["macro"]
        and d["single_mae"] < metrics["dedicated"]["single_mae"],
    )
    return dict(
        primary=main,
        scope=extra,
        passed=all(main.values()),
        exceeds_specific=all(main.values()) and all(extra.values()),
    )
