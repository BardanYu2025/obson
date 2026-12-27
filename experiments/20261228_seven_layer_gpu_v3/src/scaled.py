"""Generate the original and matched forecasts. No development future lookup in this module."""

import numpy as np
import torch
from . import readers, forecast
from .identity import CFG, read, check
from .heldout import checksum
from .ladder import DESIGN, labels, SIZES
from .horizon import targets, H, purged
from .trials import archive
from .bank import Bank
from . import budget

KEYS = (*forecast.SOURCES, "shuffle", "shuffle_scale")
ROUTES = tuple(f"{m}_{k}" for m in readers.METHODS for k in KEYS)
COMMON = tuple(
    k for k in ROUTES if not any(t in k for t in ("_content", "_initial", "_shuffle"))
)
REFERENCE = CFG["primary"][0]


def materialize(bank, index, key, cal, test, dev):
    """Exactly one source on device. Calibration and development are always disjoint."""
    cols = cal[key].shape[1]
    train = torch.empty((len(index), cols + 1), device=dev, dtype=torch.float32)
    done = 0
    for sl, x in bank.chunks(key, index):
        if sl.start != done or len(x) != sl.stop - sl.start:
            raise ValueError("incomplete library")
        train[sl, :-1].copy_(torch.as_tensor(x))
        done = sl.stop
    if done != len(index):
        raise ValueError("missing training rows")

    def stage(a):
        x = torch.empty((len(a), cols + 1), device=dev, dtype=torch.float32)
        x[:, :-1].copy_(torch.as_tensor(a))
        return x

    return train, stage(cal[key]), stage(test[key])


def matrix(a, dev):
    return torch.as_tensor(a, dtype=torch.float32, device=dev)


def extract(v):
    # Preserve the selected reader's probabilities, correcting only rounding in FP32.
    a = v.cpu().numpy().astype(np.float64)
    if (
        not np.isfinite(a).all()
        or (a[:, :3] < 0).any()
        or not np.allclose(a[:, :3].sum(1), 1, rtol=0, atol=2e-5)
    ):
        raise ValueError("invalid model forecast")
    a[:, :3] /= a[:, :3].sum(1, keepdims=True)
    return a


def one_source(
    bank,
    index,
    key,
    cal,
    test,
    scale,
    y,
    valid,
    dev,
    h,
    perm,
    *,
    schedule=None,
    fixed=None,
    fixed_only=False,
):
    """Identical normalization, seed, index order, and selection opportunities."""
    extra = key.endswith("_scale")
    only = key == "scale"
    src = key.removesuffix("_scale")
    a, b, c = materialize(bank, index, src, cal, test, dev)
    normalize, weights = readers.standardize(a, b, c, scale)
    variants = [(key, y)]
    if src == "content":
        variants.append((key.replace("content", "shuffle"), y[perm]))
    knn = (
        None
        if fixed_only
        else readers.neighbors(
            a, torch.cat((b, c)), torch.cat([v for _, v in variants], 1), extra, only
        )
    )
    normalize()

    # g is not visible to a shape-only reader. Scale alone gets its own standardization.
    def features(x):
        if only:
            return x[:, -1:]
        if not extra:
            return x[:, :-1]
        return x

    a, b, c = map(features, (a, b, c))
    outputs, meta = {}, {}
    mask, truth, audit, audit_y = valid
    for i, (name, target) in enumerate(variants):
        snapshots = {} if schedule is not None else None
        result = readers.fit(
            a,
            target,
            b[mask],
            truth,
            h,
            schedule=schedule,
            snapshots=snapshots,
            fixed_only=fixed_only,
        )
        if schedule is not None:
            values, log, state = readers.fixed_predictions(
                result, snapshots, a, target, b[mask], truth, b[audit], audit_y, c
            )
            for kind, pieces in values.items():
                fixed[kind + "_" + name] = np.stack([extract(x) for x in pieces])
            weights.update({"fixed_" + name + "_" + k: v for k, v in state.items()})
            meta[name] = {"fixed": log}
        if fixed_only:
            continue
        # Selection has ended. The final time block cannot choose an epoch.
        pred, fitted = readers.predict(result, torch.cat((b[audit], c), 0))
        votes = knn[:, 5 * i : 5 * i + 5]
        err = readers.score(votes[: len(b)][mask], truth).double().mean(0)
        held = {
            m: readers.score(p[: len(audit_y)], audit_y).double().mean(0).cpu().tolist()
            for m, p in pred.items()
        }
        held["cosine"] = (
            readers.score(votes[: len(b)][audit], audit_y)
            .double()
            .mean(0)
            .cpu()
            .tolist()
        )
        pred = {m: p[len(audit_y) :] for m, p in pred.items()}
        meta[name] = dict(
            **meta.get(name, {}),
            **result[-1],
            cosine_calibration=err.cpu().tolist(),
            forward_check=held,
        )
        for method, p in dict(pred, cosine=votes[len(b) :]).items():
            outputs[method + "_" + name] = extract(p)
        for k, v in fitted.items():
            weights[name + "_" + k] = v
    return outputs, meta, weights


def inputs(panel, root):
    with np.load(root / "fit/external.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(f["forecast_ids"], [r[2] for r in panel.fit_rows])
        cal = forecast.observed(
            panel.arrays(panel.fit_rows)[0], f["content"], f["initial"]
        )
    rows = panel.rows["development"]
    ids = np.array([r[2] for r in rows])
    with np.load(root / "native/states.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(f["ids"], ids)
        test = forecast.observed(panel.arrays(rows)[0], f["content"], f["initial"])
    return cal, test, ids, panel.tape[ids + 511, 4] / 1e4


def shared(root, part, h, plan, ids, binding, fixed_only, fixed):
    ref = root.parent / REFERENCE / part
    receipt = read(ref / "receipt.json")
    if receipt["plan"] != plan or receipt["name"] != REFERENCE + "/" + part:
        raise ValueError("different plan for shared controls")
    name = f"predictions-{h}.npz"
    check(ref / "result.json", receipt["files"]["result.json"])
    prev = read(ref / "result.json")["fits"][str(h)]
    if prev["binding"] != binding:
        raise ValueError("different control addresses or targets")

    def take(name, keys):
        check(ref / name, receipt["files"][name])
        with np.load(ref / name, allow_pickle=False) as f:
            np.testing.assert_array_equal(f["ids"], ids)
            return {k: f[k] for k in keys}

    if fixed is not None:
        fixed.update(
            take(f"fixed-{h}.npz", [k for k in COMMON if not k.startswith("cosine_")])
        )
    out = {} if fixed_only else {k: v[:, :5] for k, v in take(name, COMMON).items()}
    return out, {
        k: prev["sources"][k]
        for k in forecast.SOURCES
        if k.removesuffix("_scale") not in ("content", "initial")
    }


def experiment(size, root, folder, bank, panel, dev, plan, *, fixed_only=False):
    cal, test, ids, current = inputs(panel, root)
    train_labels = labels(panel)
    validation = targets(panel, "fit")
    fits = {}
    for h in H:
        index = panel.bank.fit[size][h]
        schedule = fixed = None
        if fixed_only or size == "large":
            seq, info = panel.schedules[size, h]
            schedule = (seq.to(dev), info)
            fixed = {}
            if (
                budget.inspect(
                    seq.numpy(), len(index), len(panel.bank.fit["large"][h]), h
                )
                != info
            ):
                raise ValueError("batch order changed")
        y = train_labels[h][index]
        earlier, late = purged(panel.future["fit"])
        valid = earlier & np.isfinite(validation[h]).all(1)
        audit = late & np.isfinite(validation[h]).all(1)
        if not audit.any() or np.any(valid & audit):
            raise ValueError("validation audit split")
        if not np.isfinite(y).all() or not valid.any():
            raise ValueError("invalid labels")
        perm = np.random.default_rng(DESIGN["seed"] + h).permutation(len(index))
        binding = dict(
            ids=checksum(panel.bank.ids[index]),
            target=checksum(y),
            validation=checksum(validation[h][valid]),
            forward=checksum(validation[h][audit]),
            shuffle=checksum(perm),
            queries=checksum(ids),
            schedule=None if schedule is None else schedule[1],
        )
        if root.name == REFERENCE:
            out, meta = {}, {}
        else:
            out, meta = shared(
                root, folder.name, h, plan, ids, binding, fixed_only, fixed
            )
        scales = np.concatenate([v for _, v in bank.chunks("scale", index)])
        scale = [matrix(a[:, 0], dev) for a in (scales, cal["scale"], test["scale"])]
        valid_pair = (
            torch.as_tensor(valid, device=dev),
            matrix(validation[h][valid], dev),
            torch.as_tensor(audit, device=dev),
            matrix(validation[h][audit], dev),
        )
        outcomes = matrix(y, dev)
        for key in forecast.SOURCES:
            if key in meta:
                continue
            print("Reading", root.name, size, h, key, len(index), flush=True)
            predictions, fit, weights = one_source(
                bank,
                index,
                key,
                cal,
                test,
                scale,
                outcomes,
                valid_pair,
                dev,
                h,
                torch.as_tensor(perm, device=dev),
                schedule=schedule,
                fixed=fixed,
                fixed_only=fixed_only,
            )
            out.update(predictions)
            meta.update(fit)
            headpath = folder / f"heads-{h}-{key}.npz"
            archive(headpath, **weights)
            with np.load(headpath, allow_pickle=False) as saved:
                if set(saved.files) != set(weights):
                    raise ValueError("incomplete saved reader")
                for field, value in weights.items():
                    np.testing.assert_array_equal(saved[field], value)
            del weights
        if set(meta) != set(KEYS):
            raise ValueError("incomplete source metadata")
        if fixed is not None:
            required = {k for k in ROUTES if not k.startswith("cosine_")}
            if set(fixed) != required or any(
                v.shape != (len(schedule[1]["marks"]), len(ids), 5)
                for v in fixed.values()
            ):
                raise ValueError("incomplete fixed predictions")
            archive(folder / f"fixed-{h}.npz", ids=ids, **fixed)
        if not fixed_only:
            if set(out) != set(ROUTES) or set(meta) != set(KEYS):
                raise ValueError("incomplete readers")
            out["constant"] = np.tile(y.mean(0), (len(ids), 1))
            out["naive"] = out["constant"].copy()
            out["naive"][:, 3] = 0.0
            out["naive"][:, 4] = np.abs(
                test["recent"][:, {1: 0, 5: 3, 15: 4}[h]]
            ) * np.exp(test["scale"][:, 0])
            for name, v in out.items():
                quote = current * np.exp(v[:, 3] / 1e4)
                if not np.isfinite(quote).all() or not (quote > 0).all():
                    raise ArithmeticError("invalid forecast price")
                out[name] = np.column_stack((v, quote))
            archive(folder / f"predictions-{h}.npz", ids=ids, **out)
        fits[str(h)] = dict(
            binding=binding,
            n=len(index),
            validation_n=int(valid.sum()),
            forward_n=int(audit.sum()),
            sources=meta,
        )
    return dict(
        training_bank=bank.identity,
        all_queries=len(ids),
        fits=fits,
        common_control_owner=REFERENCE,
    )


def run_sizes(panel, root, plan, net, zero, record):
    cache = None
    identity = None

    def run(folder):
        nonlocal cache
        if cache is None:
            cache = Bank(root, plan, root.name, panel, net, zero)
        return experiment(
            size,
            root,
            folder,
            cache,
            panel,
            next(net.parameters()).device,
            plan,
            fixed_only=extra,
        )

    for size, extra in [(s, False) for s in SIZES] + [
        (s, True) for s in budget.POOLS[:-1]
    ]:
        result = record(("matched_" if extra else "predict_") + size, run)
        if identity is not None and result["training_bank"] != identity:
            raise ValueError("different derived memory across sizes")
        identity = result["training_bank"]
    if cache is not None:
        cache.clear()
