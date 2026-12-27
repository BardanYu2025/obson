"""Descriptive matched comparisons only. No checkpoint selection or model verdict."""

import csv
import numpy as np
from . import budget, scaled, skill
from .identity import CFG, check, read, atomic, digest
from .heldout import checksum
from .forecast import errors
from .horizon import H, SPEC

NAMES = tuple(m + "_" + k for m in ("linear", "mlp") for k in scaled.KEYS)
POOLS = budget.POOLS
TASKS = ("direction", "close", "volatility")


def part(k):
    return "predict_large" if k == "large" else "matched_" + k


def submissions(work, key, protocol):
    """Require every file for all four pools before opening any future evaluation label."""
    bundle = {}
    for arm in CFG["arms"]:
        for k in POOLS:
            name = arm + "/" + part(k)
            folder = work / name
            rec = read(folder / "receipt.json")
            if rec["plan"] != key or rec["name"] != name:
                raise ValueError("unbound matched stage")
            files = rec["files"]
            check(folder / "result.json", files["result.json"])
            stats = read(folder / "result.json")["fits"]
            bundle[name] = {}
            for h in map(str, H):
                path = f"fixed-{h}.npz"
                check(folder / path, files[path])
                info = stats[h]
                schedule = info["binding"]["schedule"]
                if schedule != protocol["streams"][k][h] or schedule["n"] != info["n"]:
                    raise ValueError("wrong matched training stream")
                ref = protocol["streams"]["large"][h]
                if schedule["step_sizes"] != ref["step_sizes"] or any(
                    (m["step"], m["examples"]) != (p["step"], p["examples"])
                    for m, p in zip(schedule["marks"], ref["marks"], strict=True)
                ):
                    raise ValueError("unmatched exposure")
                bundle[name][h] = dict(file=files[path], stats=files["result.json"])
    return bundle


def loss_table(work, arm, h, sealed, observations, common):
    """Read the immutable all-query arrays. Only scoring can filter unsupported labels."""
    root = work / arm
    with np.load(root / "future_scores/outcomes.npz", allow_pickle=False) as f:
        labels, ids, blocks = f[h], f["ids"], f["blocks"]
    valid = np.isfinite(labels).all(1)
    y = labels[valid]
    cols = 3 if int(h) == 15 else 2
    scores = {}
    rows = []
    for k in POOLS:
        folder = root / part(k)
        st = sealed[arm + "/" + part(k)][h]
        path = folder / f"fixed-{h}.npz"
        check(path, st["file"])
        check(folder / "result.json", st["stats"])
        info = read(folder / "result.json")["fits"][h]
        binding = info["binding"]
        if binding["queries"] != checksum(ids) or not valid.any():
            raise ValueError("unpaired forecast origin")
        marks = binding["schedule"]["marks"]
        with np.load(path, allow_pickle=False) as f:
            if set(f.files) != {"ids", *NAMES}:
                raise ValueError("missing matched predictions")
            np.testing.assert_array_equal(f["ids"], ids)
            for name in NAMES:
                method, feature = name.split("_", 1)
                data = f[name]
                if (
                    data.shape != (len(marks), len(ids), 5)
                    or not np.isfinite(data).all()
                    or (data[:, :, :3] < 0).any()
                    or (data[:, :, 4] < 0).any()
                    or not np.allclose(data[:, :, :3].sum(-1), 1, rtol=0, atol=1e-9)
                ):
                    raise ValueError("invalid fixed-step probabilities or values")
                if name in scaled.COMMON:
                    sha = checksum(data)
                    if common.setdefault((k, h, name), sha) != sha:
                        raise ValueError("shared control changed")
                trace = info["sources"][feature]["fixed"]
                for mark, diag, p in zip(marks, trace, data, strict=True):
                    t = mark["step"]
                    if t != diag["step"]:
                        raise ValueError("fixed step mismatch")
                    losses = errors(y, p[valid])[:, :cols]
                    scores[k, t, name] = losses
                    for j in range(cols):
                        rows.append(
                            dict(
                                arm=arm,
                                task=TASKS[j] + "_" + h,
                                reader=method,
                                features=feature,
                                pool=k,
                                train_n=info["n"],
                                input_bars=observations[h][k]["history"],
                                **mark,
                                train_error=diag[method]["train"][j],
                                calibration_error=diag[method]["calibration"][j],
                                forward_error=diag[method]["forward"][j],
                                dev_n=len(y),
                                dev_error=float(losses[:, j].mean()),
                            )
                        )
    return rows, scores, blocks[valid], tuple(m["step"] for m in marks)


def pairs(steps):
    for t in steps:
        for a, b, e in (
            ("small", "medium", "history"),
            ("medium", "interior", "density"),
            ("interior", "large", "additional_origins"),
            ("medium", "large", "combined"),
        ):
            yield e, (a, t), (b, t)
    for k in POOLS:
        for u, v in [
            *zip(steps, steps[1:]),
            (steps[1], steps[-1]),
            (steps[0], steps[-1]),
        ]:
            yield "training", (k, u), (k, v)


def effects(arm, task, col, table, blocks, steps):
    """Bootstrap every prediction loss with the same market-block draws."""
    keys = list(table)
    matrix = np.column_stack([table[k][:, col] for k in keys])
    if not np.isfinite(matrix).all() or len(matrix) != len(blocks):
        raise ValueError("invalid paired loss")
    draws, effective = skill.pool(matrix, blocks)
    pos = {k: i for i, k in enumerate(keys)}
    means = matrix.mean(0)
    nblocks = len(np.unique(blocks))
    out = []
    for effect, left, right in pairs(steps):
        for name in NAMES:
            m, k = name.split("_", 1)
            i, j = pos[(*left, name)], pos[(*right, name)]

            def interval(mu, samples, relative):
                lo, hi = np.quantile(samples, [0.025, 0.975])
                out.append(
                    dict(
                        arm=arm,
                        task=task,
                        reader=m,
                        features=k,
                        relative_to=relative,
                        effect=effect,
                        from_pool=left[0],
                        from_step=left[1],
                        to_pool=right[0],
                        to_step=right[1],
                        dev_n=len(blocks),
                        blocks=nblocks,
                        effective=effective,
                        qualified=effective >= CFG["effective"],
                        gain=float(mu),
                        lower=float(lo),
                        upper=float(hi),
                    )
                )

            gain = means[i] - means[j]
            diff = draws[:, i] - draws[:, j]
            interval(gain, diff, "self")
            if k in ("content", "content_scale"):
                suffix = k[len("content") :]
                for other in ("raw", "initial"):
                    ctrl = m + "_" + other + suffix
                    a, b = pos[(*left, ctrl)], pos[(*right, ctrl)]
                    interval(
                        gain - (means[a] - means[b]),
                        diff - (draws[:, a] - draws[:, b]),
                        other,
                    )
    return out


def write_csv(path, rows):
    with atomic(path) as tmp, tmp.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def export(work, folder, sealed, protocol):
    common = {}
    rows = []
    deltas = []
    for arm in CFG["arms"]:
        for h in map(str, H):
            block, scores, groups, steps = loss_table(
                work, arm, h, sealed, protocol["addresses"], common
            )
            rows.extend(block)
            for j, what in enumerate(TASKS if int(h) == 15 else TASKS[:2]):
                deltas.extend(effects(arm, what + "_" + h, j, scores, groups, steps))
            del scores
    write_csv(folder / "fixed.csv", rows)
    write_csv(folder / "effects.csv", deltas)
    from .display import plot

    with atomic(folder / "fixed.html") as tmp:
        plot(rows, deltas, tmp)
    main = [
        r
        for r in deltas
        if r["features"] in ("content", "content_scale")
        and r["task"] in SPEC["primary"]
        and r["relative_to"] == "self"
    ]
    return dict(
        stamp=digest(sealed),
        rows=len(rows),
        paired_rows=len(deltas),
        primary_curves=main,
        qualified_is_support_only=True,
        selection=False,
        scope="descriptive paired differences only",
    )
