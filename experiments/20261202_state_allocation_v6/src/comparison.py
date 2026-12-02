"""Prospective, paired development comparison in the common source-unit study."""

import json

import numpy as np

from .common import CAPS, HORIZONS, ROOT, read_json

GUARDS = (
    "near16",
    "current_body",
    "upper",
    "lower",
    "volume",
    "open_oi",
    "close_oi",
    "delta_oi",
    "p95_open",
    "p95_high",
    "p95_low",
    "p95_close",
)
FAMILIES = ("net", "efficiency", "volatility", "drawdown", "volume", "delta_oi")
COMPONENTS = ("path", "adjacent", "Rperp", *GUARDS)
METRICS = ("R", "Rperp", *GUARDS, "U", *("U_" + field for field in FAMILIES))


def combined(means):
    """Preserve separate denominators for R's two terms and U's three horizons."""
    description = means[..., len(COMPONENTS) :].reshape(*means.shape[:-1], 3, 6)
    return np.concatenate(
        (
            means[..., :2].mean(-1, keepdims=True),
            means[..., 2 : len(COMPONENTS)],
            description.mean((-2, -1))[..., None],
            description.mean(-2),
        ),
        axis=-1,
    )


def history_components(row):
    return [
        *row["R_terms"]["deployed"],
        row["R_perp"],
        *(row["protection"][k] for k in GUARDS),
    ]


def case_matrix(review, frozen_file, step):
    path = review / f"evaluations/split-2-step-{step:07d}.jsonl"
    with path.open() as stream:
        rows = [json.loads(line) for line in stream]
    history = [r for r in rows if r["task"] == 0]
    descriptions = [r for r in rows if r["task"] == 2]
    cases = [
        (
            r["task"],
            r.get("horizon_minutes", 0),
            r["source"],
            r["row"],
            r["market_week"],
        )
        for r in history + descriptions
    ]
    matrix = np.full((len(cases), len(COMPONENTS) + 18), np.nan)
    failed = set()
    for i, row in enumerate(history):
        matrix[i, : len(COMPONENTS)] = history_components(row)
        if any(row["failed_price_queries"]["deployed"]):
            failed.add("R")
        if row["failed_blocks"]:
            failed.add("Rperp")
        failed.update(k for k in GUARDS if row["protection_failures"][k])
    with np.load(frozen_file, allow_pickle=False) as z:
        horizons, endpoints = z["horizon_minutes"], z["endpoints"]
        if horizons.ndim != 1 or endpoints.shape != (len(horizons), 2):
            raise ValueError("Unpaired frozen endpoint addresses")
        addresses = [(h, int(s), int(r)) for h, (s, r) in zip(horizons, endpoints)]
        if addresses != [
            (r["horizon_minutes"], r["source"], r["row"]) for r in descriptions
        ]:
            raise ValueError("Frozen and joint description cases differ")
        truth, pred = z["truth"].astype(float), z["prediction"].astype(float)
        expected = np.repeat(
            np.asarray(z["horizon_minutes"])[:, None] == np.array(HORIZONS), 6, axis=1
        )
        if (
            truth.shape != expected.shape
            or pred.shape != truth.shape
            or z["physical_failed"].shape != truth.shape
            or not np.array_equal(np.isfinite(truth), expected)
        ):
            raise ValueError(
                "Frozen description truth support differs from selected horizons"
            )
        sq = (pred - truth) ** 2
        bad = expected & (~np.isfinite(sq) | z["physical_failed"])
        if bad.any():
            failed.add("U")
            failed.update(
                "U_" + FAMILIES[k % 6] for k in np.flatnonzero(bad.any(axis=0))
            )
        matrix[len(history) :, len(COMPONENTS) :] = np.where(expected, sq, np.nan)
    return cases, matrix, failed, truth


def context_weeks(corpus, cases):
    longest = 0
    for sid, row in {(c[2], c[3]) for c in cases}:
        sh = corpus.shard(sid)
        for bars, cap in zip(sh.bars, CAPS):
            stop = np.searchsorted(bars["b"], row, side="right")
            if stop:
                first = bars["a"][max(0, stop - cap - 65)]
                longest = max(longest, int(sh.time[row]) + 1 - int(sh.time[first]))
    return (longest + 10079) // 10080


def paired_statistics(base, candidate, weeks, block_weeks, config):
    """One paired block draw for all instruments, horizons and endpoints."""
    group, ids = np.unique(weeks // block_weeks, return_inverse=True)
    finite = np.isfinite(base) & np.isfinite(candidate)
    equal_support = np.array_equal(np.isfinite(base), np.isfinite(candidate))
    count = np.zeros((len(group), base.shape[1]))
    sums = np.zeros((2, *count.shape))
    np.add.at(count, ids, finite)
    for total, matrix in zip(sums, (base, candidate)):
        np.add.at(total, ids, np.where(finite, matrix, 0.0))

    def means(multiplicity):
        denominator = multiplicity @ count
        results = []
        for matrix, total in zip((base, candidate), sums):
            values = np.divide(
                multiplicity @ total,
                denominator,
                out=np.full_like(denominator, np.nan),
                where=denominator > 0,
            )
            for k in ("p95_open", "p95_high", "p95_low", "p95_close"):
                col = COMPONENTS.index(k)
                rows = np.flatnonzero(finite[:, col])
                if len(rows):
                    rows = rows[np.argsort(matrix[rows, col], kind="stable")]
                    counts = np.cumsum(multiplicity[..., ids[rows]], axis=-1)
                    target = np.ceil(0.95 * counts[..., -1:])
                    index = np.argmax(counts >= target, axis=-1)
                    values[..., col] = np.where(
                        target[..., 0] > 0, matrix[rows[index], col], np.nan
                    )
            results.append(combined(values))
        return results

    p2, p3 = means(np.ones(len(group)))
    absolute = p2 <= config["near_zero"]

    def difference(a, b):
        # Near-zero reference is decided from the original sample, before resampling.
        denom = np.where(absolute, 1.0, a)
        return np.divide(b - a, denom, out=np.full_like(a, np.nan), where=denom > 0)

    point = difference(p2, p3)
    repetitions = config["replicates"]
    rng = np.random.default_rng(config["seed"])
    weights = rng.multinomial(
        len(group), np.full(len(group), 1 / len(group)), size=repetitions
    )
    boot = difference(*means(weights))
    se = np.std(boot, axis=0, ddof=1)
    support = (count > 0).sum(0)
    # Every component of a composite metric needs enough occupied blocks.
    d = support[len(COMPONENTS) :].reshape(3, 6)
    metric_support = np.r_[
        min(support[:2]), support[2 : len(COMPONENTS)], d.min(), d.min(0)
    ]
    varying = np.ptp(boot, axis=0) > 64 * np.finfo(float).eps * np.maximum(
        1.0, np.abs(point)
    )
    informed = (
        varying
        & (metric_support >= 2)
        & np.isfinite(point)
        & np.isfinite(se)
        & (se > 0)
        & np.isfinite(boot).all(axis=0)
    )
    intervals = {}
    if informed.any():
        centered = np.abs((boot[:, informed] - point[informed]) / se[informed])
        critical = float(
            np.quantile(np.max(centered, axis=1), config["confidence"], method="higher")
        )
    for j, k in enumerate(METRICS):
        valid_ci = bool(informed[j] and equal_support)

        def scalar(x):
            return float(x) if np.isfinite(x) else None

        intervals[k] = {
            "P2": scalar(p2[j]),
            "P3": scalar(p3[j]),
            "change": scalar(point[j]),
            "units": "absolute" if absolute[j] else "relative",
            "occupied_blocks": int(metric_support[j]),
            "sufficient_blocks": bool(metric_support[j] >= config["minimum_blocks"]),
            "simultaneous_95": [
                float(point[j] - critical * se[j]),
                float(point[j] + critical * se[j]),
            ]
            if valid_ci
            else None,
        }
    return {
        "block_weeks": block_weeks,
        "occupied_blocks": len(group),
        "equal_support": equal_support,
        "metrics": intervals,
    }


def limit_for(name, metric, rules):
    if metric["units"] == "absolute":
        return rules["development_blocks"]["absolute_loss_tolerance"]
    if name == "R":
        return rules["relative_R_gain"]
    if name == "Rperp":
        return rules["R_perp_protection"]
    if name in ("near16", "current_body"):
        return rules["near16_and_current_body_protection"]
    if name == "U":
        return rules["U_protection"]
    return rules["individual_family_and_tail_protection"]


def interpret(results, failures, rules, *, qualified_design=True):
    def metric(seed, name):
        return results[str(seed)][0]["metrics"][name]

    def good_price(seed):
        r = metric(seed, "R")
        return (
            "R" not in failures[str(seed)]
            and r["change"] is not None
            and r["change"] <= -limit_for("R", r, rules)
        )

    all_support = all(run["equal_support"] for runs in results.values() for run in runs)
    description_loss = any(
        name not in failures["42"]
        and m["change"] is not None
        and m["change"] > limit_for(name, m, rules)
        for name, m in results["42"][0]["metrics"].items()
        if name.startswith("U")
    )
    trigger = (
        all_support and all(good_price(seed) for seed in (42, 43)) and description_loss
    )
    reasons = []
    usable = (
        qualified_design
        and all_support
        and not any(failures.values())
        and all(
            m["change"] is not None and m["sufficient_blocks"]
            for runs in results.values()
            for run in runs
            for m in run["metrics"].values()
        )
    )
    if not qualified_design:
        reasons.append("prescore_whole_block_support_below_minimum")
    if not usable:
        reasons.append("missing_or_invalid_paired_evidence")
    if not good_price(42):
        reasons.append("seed_42_history_gain_below_threshold")
    confirmation = metric(43, "R")["change"]
    if confirmation is None or confirmation >= 0:
        reasons.append("seed_43_history_gain_unconfirmed")
    for seed in ("42", "43"):
        for name, m in results[seed][0]["metrics"].items():
            if (
                name != "R"
                and m["change"] is not None
                and m["change"] > limit_for(name, m, rules)
            ):
                reasons.append(f"seed_{seed}_protection_breached:{name}")
    for run in results["42"]:
        for name, m in run["metrics"].items():
            ci = m["simultaneous_95"]
            if not ci or (
                ci[1] >= 0 if name == "R" else ci[1] > limit_for(name, m, rules)
            ):
                reasons.append(f"interval_does_not_clear:{run['block_weeks']}w:{name}")
    promotable = usable and not reasons
    chosen = ("P3" if promotable else "P2") if usable else None
    return {
        "selected_for_next_stage": chosen,
        "decision": "advance_P3"
        if promotable
        else ("retain_reference_P2" if usable else "review_invalid_evidence"),
        "decision_reasons": reasons,
        "research_relative_criteria_met": bool(promotable),
        "conditional_direct_heads": bool(trigger and usable),
        "scope": "Research architecture selection on development. Practical use and independent confirmation remain separate.",
    }


def compare(reviews, folder, corpus, step, design):
    from .selection import support_id

    rules = read_json(ROOT / "configs/protocol.json")["comparison"]
    config = rules["development_blocks"]
    samples = {}
    cases = labels = None
    failures = {}
    for seed in (42, 43):
        errors = set()
        for arm in ("P2", "P3"):
            name = f"{arm}-{seed}"
            addr, samples[name], failed, truth = case_matrix(
                reviews[name], folder / f"description-development-{name}.npz", step
            )
            if cases is not None and (
                addr != cases or not np.array_equal(truth, labels, equal_nan=True)
            ):
                raise ValueError(
                    "Methods did not receive identical development cases and description labels"
                )
            cases, labels = addr, truth
            errors.update(failed)
        failures[str(seed)] = sorted(errors)
    if [list(c) for c in cases] != design["cases"]:
        raise ValueError(
            "Scored development cases differ from the pretraining manifest"
        )
    for key, values in samples.items():
        if (
            not failures[key[-2:]]
            and support_id(np.isfinite(values)) != design["truth_support_sha256"]
        ):
            raise ValueError(
                "Scored metric support differs from the pretraining manifest"
            )
    weeks = np.asarray([case[-1] for case in cases], dtype=int)
    span = context_weeks(corpus, cases)
    length = max(span, config["base_weeks_min"])
    sizes = (length, 2 * length)
    if (
        list(sizes) != [t["weeks"] for t in design["scales"]]
        or span != design["longest_context_weeks"]
    ):
        raise ValueError(
            "Scored market block lengths differ from the pretraining manifest"
        )
    results = {
        str(seed): [
            paired_statistics(
                samples[f"P2-{seed}"], samples[f"P3-{seed}"], weeks, size, config
            )
            for size in sizes
        ]
        for seed in (42, 43)
    }
    for seed, runs in results.items():
        for run in runs:
            for name in failures[seed]:
                run["metrics"][name].update(
                    P2=None,
                    P3=None,
                    change=None,
                    simultaneous_95=None,
                    invalid_reason="eligible numerical failure",
                )
    return {
        "pretraining_design": {
            "qualified": design["qualified"],
            "complete_joint_blocks": [
                t["complete_with_all_components"] for t in design["scales"]
            ],
        },
        "maximum_context_weeks_rounded_up": span,
        "seeds": results,
        "failures": failures,
        **interpret(results, failures, rules, qualified_design=design["qualified"]),
    }
