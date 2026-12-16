"""Run frozen encoders. Only train-split PCA and calibration-only linear algebra."""

import numpy as np

from .data import digest, swap
from .identity import CFG, SOURCE, atomic, check, read, save, sha
from .parents import assert_frozen
from .representations import collect, fit_basis
from .score import decision, paired_scores, primary


def receipt(path):
    return dict(bytes=path.stat().st_size, sha256=sha(path))


def smoke(model, bars, train, basis):
    # Full paired pipeline on training-only examples. No development scores.
    out = {}
    for field, task in [(1, "high"), (2, "low")]:
        rows = bars["x"][train["ix"][:, None] + np.array(CFG["positions"]) - 1, :4]
        _, ok = swap(rows, field)
        count = min(CFG["batch"], len(train["ix"]))
        half = count // 2
        keep = np.flatnonzero(ok)[:count]
        if len(keep) != count:
            raise ValueError("preflight training examples")
        cohort = {k: v[keep] for k, v in train.items()}
        y = np.where(rows[keep, 0, field] > rows[keep, 1, field], 1, -1)
        views = [collect(model, bars, cohort, basis, t, field) for t in CFG["ends"]]
        collect(model, bars, cohort, basis, CFG["expired"], field)
        _, pred, _ = paired_scores(
            [{k: x[:half] for k, x in r.items()} for r in views],
            [{k: x[half:] for k, x in r.items()} for r in views],
            y[:half],
            y[half:],
            np.arange(count - half),
        )
        out[task] = [digest(r[k]) for r in views for k in ["H", "X", "U", "PCA"]]
        if not primary(pred["raw"], y[half:]).all():
            raise ValueError("raw control")
    return out


def evaluate(model, bars, panels, basis, task):
    field = {"high": 1, "low": 2}[task]
    cal = panels["calibration"][task]
    dev = panels["development"][task]

    def get(g):
        matrices = [collect(model, bars, g, basis, t, field) for t in CFG["ends"]]
        expired = collect(model, bars, g, basis, CFG["expired"], field)
        if not expired["expired"].all():
            raise ValueError("expiry")
        return matrices

    c, d = get(cal), get(dev)
    summary, pred, coef = paired_scores(c, d, cal["y"], dev["y"], dev["block"])
    summary.update(
        expired_verified=len(cal["ix"]) + len(dev["ix"]),
        state_bytes=dict(H=4096, X=65536, U=512, PCA=512, extrema=512),
        pca_shared_bytes=sum(z.nbytes for z in basis),
        count=len(dev["ix"]),
    )
    return summary, dict(
        **pred, **dev, **coef, center=basis[0], axes=basis[1], calibration_ix=cal["ix"]
    )


def paths(work, key):
    return [
        work / "records" / (key + suffix) for suffix in (".json", ".npz", ".receipt")
    ]


def store(work, key, plan, summary, arrays):
    meta, data, done = paths(work, key)
    if done.exists():
        raise FileExistsError(done)
    with atomic(data) as tmp:
        with tmp.open("wb") as f:
            np.savez_compressed(f, **arrays)
    save(meta, dict(key=key, plan=plan, summary=summary))
    save(done, {p.name: receipt(p) for p in [meta, data]})


def verify_record(work, key, plan):
    meta, data, done = paths(work, key)
    stamp = read(done)
    for path in [meta, data]:
        check(path, stamp[path.name])
    out = read(meta)
    if out["key"] != key or out["plan"] != plan:
        raise ValueError("unpaired record")
    s = out["summary"]
    with np.load(data, allow_pickle=False) as a:
        y = a["y"]
        task = key.split("_")[1]
        if (
            digest(a["ix"]) != SOURCE["panel"]["development"][task]["addresses"]
            or digest(a["calibration_ix"])
            != SOURCE["panel"]["calibration"][task]["addresses"]
            or not np.isin(y, [-1, 1]).all()
            or not (len(y) == s["count"] == len(a["block"]))
        ):
            raise ValueError("Address replay failed")
        hits = {}
        for k, scores in s["readers"].items():
            values = a[k]
            if values.shape != (len(y), 3, 2):
                raise ValueError("Prediction shape")
            ok = values == np.stack([y, -y], 1)[:, None, :]
            hits[k] = primary(values, y)
            if (
                scores["primary"] != hits[k].mean()
                or scores["balanced"] != ok.mean()
                or scores["paired"] != ok.all(2).mean(0).tolist()
                or scores["original"] != ok[:, :, 0].mean(0).tolist()
                or scores["intervened"] != ok[:, :, 1].mean(0).tolist()
                or scores["abstain"] != (values == 0).mean()
            ):
                raise ValueError("Replayed predictions disagree")
        if not hits["raw"].all() or s["readers"]["close"]["balanced"] != 0.5:
            raise ValueError("Failed null or positive control")
        for k, counts in s["collision_by_end"].items():
            post = a["equal_" + k]
            if (
                post.mean(0).tolist() != counts
                or s["upper_balanced"][k] != 1.0 - float(np.mean(counts)) / 2
                or s["upper_joint"][k] != (~post.any(1)).mean()
            ):
                raise ValueError("Collision counts")
            if (
                k in s["rounding_only"]
                and (post & ~a["equal_" + k + "_before"]).mean()
                != s["rounding_only"][k]
            ):
                raise ValueError("Rounding counts")
        return dict(key=key, block=a["block"], hits=hits, summary=s)


def keys():
    return [
        f"{seed}_{task}_{arm}_{kind}"
        for seed in CFG["seeds"]
        for arm in CFG["arms"]
        for kind in ("trained", "zero")
        for task in ("high", "low")
    ]


def replay(work):
    check(work / "plan.json", read(work / "plan-receipt.json"))
    plan = sha(work / "plan.json")
    return decision([verify_record(work, key, plan) for key in keys()])


def execute_seed(work, bars, panels, seed, models, plan=None):
    note = SOURCE["archives"][str(seed)]["latest"]
    checks = {}
    for j, arm in enumerate(CFG["arms"]):
        for model, kind in zip(models[arm], ("trained", "zero"), strict=True):
            expected = note["final"][j] if kind == "trained" else note["initial"]
            assert_frozen(model, expected)
            tag = f"{seed}_{arm}_{kind}"
            basis = fit_basis(model, bars, panels["train"])
            checks[tag] = dict(
                fingerprint=expected,
                smoke=smoke(model, bars, panels["train"], basis),
                projection=[digest(t) for t in basis],
            )
            if plan is not None:
                if read(work / "plan.json")["checks"][tag] != checks[tag]:
                    raise ValueError("Preflight replay mismatch: " + tag)
                for task in ("high", "low"):
                    key = f"{seed}_{task}_{arm}_{kind}"
                    if not paths(work, key)[2].exists():
                        print("Computing", key, flush=True)
                        summary, arrays = evaluate(model, bars, panels, basis, task)
                        assert_frozen(model, expected)
                        store(work, key, plan, summary, arrays)
                    rec = verify_record(work, key, plan)
                    print(
                        key, "verified", rec["summary"]["count"], "parents", flush=True
                    )
            assert_frozen(model, expected)
    return checks
