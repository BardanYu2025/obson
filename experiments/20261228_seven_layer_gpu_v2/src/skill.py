"""After the prediction receipt, assess future outcomes using matched block resampling."""

import numpy as np

from .forecast import METHODS, ROUTES, errors
from .horizon import H, SPEC, targets, eligible
from .identity import CFG, read, sha
from .trials import archive, load_npz
from .heldout import checksum


def calibration(y, p):
    # Probabilities in down, flat, up order, including exact endpoint one.
    ans = y[:, :3].argmax(1)
    pred = p[:, :3].argmax(1)
    confusion = np.bincount(ans * 3 + pred, minlength=9).reshape(3, 3)
    support = confusion.sum(1)
    by_class = []
    for j in range(3):
        bucket = np.minimum((p[:, j] * 10).astype(int), 9)
        by_class.append(
            [
                [
                    int((bucket == k).sum()),
                    float(p[bucket == k, j].mean()),
                    float(y[bucket == k, j].mean()),
                ]
                if (bucket == k).any()
                else [0, None, None]
                for k in range(10)
            ]
        )
    return dict(
        accuracy=float((ans == pred).mean()),
        confusion=confusion.tolist(),
        recall=[
            float(confusion[j, j] / n) if n else None for j, n in enumerate(support)
        ],
        probability_bins=by_class,
    )


def pool(loss, b):
    _, ix = np.unique(b, return_inverse=True)
    n = np.bincount(ix)
    total = np.zeros((len(n), loss.shape[1]))
    np.add.at(total, ix, loss)
    rng = np.random.default_rng(SPEC["seed"])
    draw = rng.multinomial(len(n), np.full(len(n), 1 / len(n)), size=SPEC["draws"])
    means = (draw @ total) / (draw @ n)[:, None]
    effective = float(len(ix) ** 2 / (n @ n))
    return means, effective


def compare(task, values, blocks, methods=METHODS, decisive=True):
    """One-sided simultaneous screen. Each claim requires beating EVERY fixed control."""
    keys = list(values)
    losses = np.column_stack(list(values.values()))
    if not np.isfinite(losses).all() or len(losses) != len(blocks):
        raise ValueError("nonfinite or unpaired future errors")
    mean = losses.mean(0)
    sampled, eff = pool(losses, blocks)
    primary = decisive and task in SPEC["primary"]
    # Three outcomes x readers x with/without scale. IUT across controls and seeds.
    tail = SPEC["alpha"] / (len(SPEC["primary"]) * len(methods) * 2)
    checks = {}
    for method in methods:
        for suffix in ("", "_scale"):
            name = method + "_content" + suffix
            controls = ["constant", "naive"] + [
                method + "_" + key + suffix
                for key in ("initial", "raw", "close", "recent", "shuffle")
            ]
            if suffix:
                controls.extend([method + "_scale", method + "_content"])
            i = keys.index(name)
            diffs = {}
            for key in controls:
                j = keys.index(key)
                diff = sampled[:, j] - sampled[:, i]
                diffs[key] = dict(
                    gain=float(mean[j] - mean[i]),
                    lower=float(np.quantile(diff, tail)),
                    ci95=np.quantile(diff, [0.025, 0.975]).tolist(),
                )
            status = "descriptive"
            if primary:
                if eff < CFG["effective"]:
                    status = "unqualified"
                elif all(q["lower"] > 1e-12 for q in diffs.values()):
                    status = "incremental"
                else:
                    status = "not_established"
            checks[name] = dict(status=status, against=diffs)
    return dict(
        n=len(blocks),
        effective=eff,
        blocks=len(np.unique(blocks)),
        mean_error=dict(zip(keys, mean.tolist())),
        checks=checks,
        tail=tail,
    )


def submissions(work, plan, name="predict"):
    result = {}
    for arm in CFG["arms"]:
        pred = work / arm / name
        receipt = read(pred / "receipt.json")
        if receipt["name"] != arm + "/" + name or receipt["plan"] != plan:
            raise ValueError("unbound forecast")
        result[arm] = {}
        for h in H:
            key = f"predictions-{h}.npz"
            wanted = receipt["files"][key]["sha256"]
            if sha(pred / key) != wanted:
                raise ValueError("uncommitted predictions")
            result[arm][key] = wanted
    return result


def score(
    panel, root, folder, stage="predict", methods=METHODS, routes=ROUTES, decisive=False
):
    # Check the committed prediction receipt BEFORE constructing any development labels.
    pred = root / stage
    r = read(pred / "receipt.json")
    for h in H:
        name = f"predictions-{h}.npz"
        if sha(pred / name) != r["files"][name]["sha256"]:
            raise ValueError("forecast changed before scoring")
    truth = targets(panel, "development")
    rows = panel.rows["development"]
    ids = np.array([row[2] for row in rows])
    blocks = np.array([row[3] for row in rows])
    current = panel.tape[ids + 511, 4] / 1e4
    ticks = np.array([panel.ticks.get(row[1], 0.0) for row in rows])
    tasks = {}
    results = {}
    controls = {}
    outcomes = {}
    for h in H:
        data = load_npz(pred / f"predictions-{h}.npz")
        np.testing.assert_array_equal(data.pop("ids"), ids)
        if set(data) != set(routes) | {"naive", "constant"}:
            raise ValueError("missing control")
        use = eligible(panel.future["development"], h)
        y = truth[h][use]
        outcomes[str(h)] = truth[h]
        if not len(y) or not np.isfinite(y).all():
            raise ValueError("no evaluation coverage")
        e = {}
        per = {}
        if h == 1:
            unit = ticks[use]
            # The static table is scoring metadata only. Grid eligibility was audited
            # independently on the sealed tape, verify the target grid here as well.
            actual = panel.tape[ids[use] + 512, 4] / 1e4
            if (unit <= 0).any() or not np.allclose(
                actual / unit, np.rint(actual / unit), rtol=0, atol=1e-6
            ):
                raise ValueError("invalid one-minute grid")
        for name, v in data.items():
            if (
                v.shape != (len(ids), 6)
                or not np.isfinite(v).all()
                or not np.allclose(v[:, :3].sum(1), 1, rtol=0, atol=1e-9)
                or (v[:, :3] < 0).any()
                or (v[:, 4] < 0).any()
            ):
                raise ValueError("invalid all-query scores")
            if (
                "_content" not in name
                and "_initial" not in name
                and "_shuffle" not in name
            ):
                controls[f"{name}_{h}"] = checksum(v)
            np.testing.assert_allclose(
                v[:, 5], current * np.exp(v[:, 3] / 1e4), rtol=1e-12, atol=0.0
            )
            scored = v[use]
            e[name] = errors(y, scored)
            per[name] = calibration(y, scored)
            if h == 1:
                quote = scored[:, 5]
                gap = np.abs(quote - actual) / unit
                if not np.isfinite(gap).all():
                    raise ArithmeticError("invalid reconstructed forecast")
                per[name].update(
                    tick_mae=float(gap.mean()),
                    within_one_tick=float((gap <= 1 + 1e-8).mean()),
                )
        results[str(h)] = dict(
            eligible=int(use.sum()),
            excluded=int((~use).sum()),
            classes=y[:, :3].sum(0).astype(int).tolist(),
            by_method=per,
        )
        for col, what in enumerate(("direction", "close", "volatility")):
            if col == 2 and h != 15:
                continue
            title = what + "_" + str(h)
            tasks[title] = compare(
                title,
                {k: v[:, col] for k, v in e.items()},
                blocks[use],
                methods,
                decisive,
            )
    archive(folder / "outcomes.npz", ids=ids, blocks=blocks, **outcomes)
    return dict(
        questions=tasks,
        detail=results,
        controls=controls,
        truth={k: checksum(v) for k, v in outcomes.items()},
        prediction_sha={
            f"predictions-{h}.npz": r["files"][f"predictions-{h}.npz"]["sha256"]
            for h in H
        },
    )


def consensus(all_results, work=None, methods=METHODS, stage="predict"):
    if set(all_results) != set(CFG["arms"]):
        raise ValueError("missing frozen result")
    ref = CFG["primary"][0]
    for arm, row in all_results.items():
        if row["truth"] != all_results[ref]["truth"]:
            raise ValueError("different forecast truth")
        expected = all_results[ref]["controls"]
        if set(row["controls"]) != set(expected):
            raise ValueError("different non-neural controls")
        for tag, stamp in expected.items():
            if row["controls"][tag] == stamp:
                continue
            # Allow last-place CPU linear algebra drift only, with the exact
            # differing digests recorded in both score reports. Never change answers.
            if work is None:
                raise ValueError("different non-neural controls")
            name, h = tag.rsplit("_", 1)

            def load(a):
                with np.load(
                    work / a / stage / f"predictions-{h}.npz", allow_pickle=False
                ) as f:
                    return f[name]

            np.testing.assert_allclose(
                load(ref), load(arm), rtol=1e-10, atol=1e-10, equal_nan=False
            )
    verdict = {}
    for t in SPEC["primary"]:
        verdict[t] = {}
        for method in methods:
            for extra in ("", "_scale"):
                key = method + "_content" + extra
                votes = [
                    all_results[a]["questions"][t]["checks"][key]["status"]
                    for a in CFG["primary"]
                ]
                verdict[t][key] = (
                    "unqualified"
                    if "unqualified" in votes
                    else "descriptive"
                    if all(v == "descriptive" for v in votes)
                    else "incremental"
                    if all(v == "incremental" for v in votes)
                    else "not_established"
                )
    return verdict
