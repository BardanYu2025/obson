"""No neural execution. Compare saved normalized vectors to held-out class prototypes."""

import numpy as np
from .panel import P


def unit(x):
    return x / np.maximum(1e-12, np.linalg.norm(x, axis=-1, keepdims=True))


def predict(bank, dev, draws):
    if not np.isfinite(bank).all() or not np.isfinite(dev).all():
        raise ValueError("nonfinite vectors")
    bank, dev = bank.astype(float), dev.astype(float)
    margin = np.full((len(dev), P["draws"]), np.nan)
    for idx, q in draws:
        centers = unit(bank[idx].mean(2))
        margin[q] = dev[q] @ (centers[:, 1] - centers[:, 0]).T
    if not np.isfinite(margin).all():
        raise ValueError("unscored query")
    return margin


def resamples():
    rng = np.random.default_rng(P["seed"] + 99)

    def weights(n):
        return rng.multinomial(n, np.full(n, 1 / n), P["rounds"])

    return weights(P["blocks"]), weights(P["draws"])


def accuracy(margin, y, bids, weight, boot):
    hit = 0.5 + 0.5 * np.sign(y[:, None] * margin)
    if np.any(weight[y == 0]):
        raise ValueError("neutral weight")
    totals = np.bincount(bids, weight, minlength=P["blocks"])
    scores = np.stack(
        [(hit[bids == i] * weight[bids == i, None]).sum(0) for i in range(len(totals))]
    )
    direct = float(scores.mean(1).sum() / totals.sum())
    bw, sw = boot
    counts = bw @ totals
    if np.any(counts <= 0):
        raise ValueError("resampling unsupported")
    curve = ((bw @ scores) * sw).sum(1) / counts / sw.sum(1)
    all_balanced = float(np.mean([hit[y == k].mean() for k in (-1, 1)]))
    return direct, curve, all_balanced


def score(vectors, schedule, boot):
    estimates = []
    per_draw = {}
    for key, (y, block, w, draw) in zip(P["fields"], schedule, strict=True):
        margin = predict(*vectors, draw)
        per_draw[key] = margin
        estimates.append(accuracy(margin, y, block, w, boot))
    point = np.array([v[0] for v in estimates])
    curve = np.stack([v[1] for v in estimates])
    info = dict(
        by_task=point.tolist(),
        macro=float(point.mean()),
        ci95=np.quantile(curve.mean(0), [0.025, 0.975]).tolist(),
        unpaired_balanced=[v[2] for v in estimates],
    )
    return info, curve.mean(0), per_draw


def comparison(left, right):
    ls, a = left[:2]
    rs, b = right[:2]
    return dict(
        difference=ls["macro"] - rs["macro"],
        by_task=(np.array(ls["by_task"]) - rs["by_task"]).tolist(),
        ci95=np.quantile(a - b, [0.025, 0.975]).tolist(),
    )


def summarize(data):
    out = {}
    for scope in ("whole", "address"):
        current = {}
        for first, second in [
            ("control", "initial"),
            ("example", "initial"),
            ("example", "control"),
        ]:
            rows = {}
            for seed in P["seeds"]:
                arms = data[scope, seed]
                rows[str(seed)] = comparison(arms[first], arms[second])
            common = (np.array([v["by_task"] for v in rows.values()]) > 0).all(0)
            passed = bool(
                common.sum() >= 2
                and all(
                    v["difference"] >= P["minimum_effect"]
                    and v["ci95"][0] > 0
                    and data[scope, int(seed)][first][0]["ci95"][0] > 0.5
                    for seed, v in rows.items()
                )
            )
            current[first + "_vs_" + second] = dict(
                rows=rows, common_gains=common.tolist(), passed=passed
            )
        # For attribution, require the same two tasks improve against BOTH references,
        # not a different pair for each test.
        common_both = np.logical_and(
            current["example_vs_initial"]["common_gains"],
            current["example_vs_control"]["common_gains"],
        )
        current["example_increment"] = (
            int(common_both.sum()) >= 2
            and current["example_vs_initial"]["passed"]
            and current["example_vs_control"]["passed"]
        )
        current["common_vs_both"] = common_both.tolist()
        current["base_learning"] = current["control_vs_initial"]["passed"]
        current["example_learning"] = current["example_vs_initial"]["passed"]
        out[scope] = current
    # Whole-chart same-task evidence drives the small-model decision. No model selection.
    a = out["whole"]
    if a["example_increment"]:
        status = "example_capacity_comparison_eligible"
    elif a["base_learning"]:
        status = "base_capacity_comparison_eligible_example_unresolved"
    elif a["example_learning"]:
        status = "paired_capacity_comparison_eligible_attribution_unresolved"
    else:
        status = "no_clear_learning_evidence_review_only"
    out.update(
        scaling_screen=status,
        near_transfer=out["address"]["example_increment"],
        deployment_approved=False,
        automatic_training=False,
    )
    return out


def progress(trace):
    # The penultimate and terminal windows each span a whole number of length,
    # role and mask cycles. Training outcomes do not select a checkpoint.
    if trace.shape != (4096, 2, 12) or not np.isfinite(trace).all():
        raise ValueError("paired trace")
    if not np.array_equal(trace[0, 0, :7], trace[0, 1, :7]):
        raise ValueError("initial mismatch")
    result = {}
    for start in (256, 2176, 3136, 3616):
        r = trace[start : start + 480]
        lens = np.arange(start, start + len(r)) % 6
        result[str(start + 1)] = dict(
            last=start + 480,
            terms=r[:, :, :6].mean(0).tolist(),
            example_loss_by_length=[
                r[lens == i, :, 5].mean(0).tolist() for i in range(6)
            ],
            clip_fraction=(r[:, :, 7] > 1).mean(0).tolist(),
        )
    return result
