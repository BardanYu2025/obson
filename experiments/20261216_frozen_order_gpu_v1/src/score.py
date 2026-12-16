"""Single-version probes. Pair identity and labels are used only in calibration and scoring."""

import numpy as np

from .identity import CFG

READERS = (
    "H",
    "X",
    "H_offset",
    "X_offset",
    "table",
    "U",
    "PCA",
    "U_before",
    "PCA_before",
)
DIRECT = ("raw", "close", "decoded", "extrema")


def truth(y):
    return np.stack((y, -y), axis=1)


def fit(a, y):
    x = a.reshape(len(a) * 2, -1).astype("f8")
    target = truth(y).ravel().astype("f8")
    mean = x.mean(0)
    scale = x.std(0)
    inv = np.divide(1.0, scale, out=np.zeros_like(scale), where=scale > 0)
    z = (x - mean) * inv
    penalty = len(x) * CFG["ridge"] * np.eye(x.shape[1])
    beta = np.linalg.solve(z.T @ z + penalty, z.T @ (target - target.mean()))
    # Store the calibration transform explicitly. No development statistics.
    return np.stack([mean, inv, beta, np.full_like(beta, target.mean())])


def predict(a, params):
    mean, inv, beta, bias = params
    x = a.astype("f8")
    scores = (((x - mean) * inv) @ beta) + bias[0]
    if not np.isfinite(scores).all():
        raise FloatingPointError("linear scores")
    return np.where(scores > 0, 1, -1).astype("i1")


def derange(block):
    # No input, including the version bit, should identify the paired label in the null.
    if len(block) < 2:
        raise ValueError("negative control requires multiple parents")
    order = np.arange(len(block))
    for k in np.unique(block):
        idx = np.flatnonzero(block == k)
        if len(idx) > 1:
            order[idx] = np.roll(idx, 1)
        else:
            order[idx] = (idx + 1) % len(order)
    if np.any(order == np.arange(len(order))):
        raise ValueError("unchanged control")
    return order


def paired_scores(cal, dev, ycal, ydev, block):
    pred = {}
    readers = {}
    expected = truth(ydev)
    swap = derange(block)
    for j, (a, b) in enumerate(zip(cal, dev, strict=True)):
        for key in READERS:
            w = fit(a[key], ycal)
            readers[f"t{j}_{key}"] = w
            pred.setdefault(key, []).append(predict(b[key], w))
        for key in DIRECT:
            pred.setdefault(key, []).append(b[key].astype("i1"))
        unrelated = predict(b["U"][swap], readers[f"t{j}_U"])
        pred.setdefault("U_shuffled", []).append(unrelated)
        # Use exactly the same unrelated summary for both versions of the target.
        null = predict(b["U"][swap, 0], readers[f"t{j}_U"])
        pred.setdefault("U_other", []).append(np.repeat(null[:, None], 2, axis=1))
        if not np.array_equal(b["raw"], expected) or not np.array_equal(
            a["raw"], truth(ycal)
        ):
            raise ValueError("Raw truth disagrees with physical address")
    pred["U_other_time"] = [
        predict(r["U"], readers[f"t{(j + 1) % 3}_U"]) for j, r in enumerate(dev)
    ]
    predictions = {k: np.stack(v, axis=1) for k, v in pred.items()}
    record = {}
    for name, values in predictions.items():
        ok = values == expected[:, None, :]
        joint = ok.all(2)
        record[name] = dict(
            original=ok[:, :, 0].mean(0).tolist(),
            intervened=ok[:, :, 1].mean(0).tolist(),
            paired=joint.mean(0).tolist(),
            balanced=float(ok.mean()),
            primary=float(joint.all(1).mean()),
            abstain=float((values == 0).mean()),
        )
        if name in ("close", "U_other", "X_offset", "H_offset") and (
            ok.mean() != 0.5 or joint.any()
        ):
            raise ValueError("Failed chance control")
    equal = {
        k: np.stack([d[k] for d in dev], axis=1)
        for k in dev[0]
        if k.startswith("equal_")
    }
    same = {k[6:]: v.mean(0).tolist() for k, v in equal.items()}
    for key in ("H", "U", "X", "PCA", "U_before", "PCA_before", "table"):
        label = {"H": "H_rows", "X": "X_rows", "table": "extrema"}.get(key, key)
        same_input = equal["equal_" + label]
        if np.any(
            same_input & (predictions[key][:, :, 0] != predictions[key][:, :, 1])
        ):
            raise ValueError("Identical inputs produced different predictions")
    rounding = {}
    for k in ("H", "U", "PCA"):
        raw = equal["equal_" + k + "_before"]
        post = equal["equal_" + k]
        if (raw & ~post).any():
            raise ValueError("Rounding inconsistency")
        rounding[k] = float((post & ~raw).mean())
    return (
        dict(
            readers=record,
            collision_by_end=same,
            rounding_only=rounding,
            upper_balanced={k: 1.0 - float(np.mean(v)) / 2 for k, v in same.items()},
            upper_joint={k[6:]: float((~v.any(1)).mean()) for k, v in equal.items()},
        ),
        {**predictions, **equal},
        readers,
    )


def primary(pred, y):
    return (pred == truth(y)[:, None, :]).all((1, 2))


def compare(a, b, block):
    # The same block draws are used for every arm and seed on a given question.
    blocks, index = np.unique(block, return_inverse=True)
    n = np.bincount(index)
    delta = a.astype(float) - b.astype(float)
    mass = np.bincount(index, weights=delta)
    draws = np.random.default_rng(CFG["random_seed"]).integers(
        len(n), size=(CFG["rounds"], len(n))
    )
    values = mass[draws].sum(1) / n[draws].sum(1)
    return dict(
        delta=float(delta.mean()),
        ci95=np.quantile(values, [0.025, 0.975]).tolist(),
        blocks=blocks.tolist(),
        counts=n.tolist(),
        net_hits=mass.astype(int).tolist(),
    )


def interpret(summary, deltas):
    r = summary["readers"]
    t = CFG["rules"]
    if max(summary["rounding_only"][k] for k in ("H", "U")) >= t["collision"]:
        return "precision_first"
    if r["decoded"]["balanced"] < t["recovered"]:
        return "unresolved_replay"
    if r["X"]["balanced"] < t["poor"]:
        return "local_or_reader"
    if (
        r["X"]["primary"] >= t["strong"]
        and deltas["X-U"]["delta"] >= t["gap"]
        and deltas["PCA-U"]["delta"] >= t["advantage"]
        and deltas["PCA-U"]["ci95"][0] > 0
    ):
        return "address_write_candidate"
    if r["U"]["primary"] >= t["strong"] and deltas["X-U"]["delta"] <= t["tolerance"]:
        return "query_candidate"
    return "unresolved"


def decision(records):
    report = {}
    for row in records:
        key = row["key"]
        stats = row["summary"]
        hits = row["hits"]
        delta = {
            k + "-U": compare(hits[k], hits["U"], row["block"])
            for k in ["X", "PCA", "U_before", "decoded", "extrema", "table", "raw"]
        }
        d = dict(scores=stats, comparisons=delta, branch=interpret(stats, delta))
        if key.endswith("_trained"):
            other = next(
                v for v in records if v["key"] == key.removesuffix("_trained") + "_zero"
            )
            if not np.array_equal(other["block"], row["block"]):
                raise ValueError("not paired")
            d["trained_minus_zero"] = {
                k: compare(hits[k], other["hits"][k], row["block"])
                for k in ["H", "X", "U", "PCA"]
            }
        report[key] = d
    main = [r for k, r in report.items() if k.endswith("_current_trained")]
    if len(main) != 4 or len(report) != 16:
        raise ValueError("incomplete matrix")
    conclusions = {r["branch"] for r in main}
    action = next(iter(conclusions)) if len(conclusions) == 1 else "unresolved"
    return dict(
        primary=action,
        updates=0,
        scope="one-minute development, causal interventions only",
        learned_U_consistent=all(
            r["trained_minus_zero"]["U"]["ci95"][0] > 0 for r in main
        ),
        runs=report,
    )
