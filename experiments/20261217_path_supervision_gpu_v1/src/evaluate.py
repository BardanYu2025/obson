"""Independent answers from serialized memories. No optimizer, no score-driven fitting."""

import hashlib
import numpy as np
import torch
from .identity import CFG, atomic, save
from .panel import TASKS
from .relative import relative, restore
from .train import ARMS, initialized, extension


def archive(path, table):
    with atomic(path) as f, f.open("wb") as stream:
        np.savez_compressed(stream, **table)


@torch.no_grad()
def roundtrip(memory, p):
    device = next(memory.parameters()).device
    x = relative(p)
    z = memory(torch.from_numpy(x).to(device)).cpu().numpy().astype("<f8", copy=False)
    # The price reader and the retrieval code have only the stored coordinates.
    stored = np.frombuffer(z.tobytes(), dtype="<f8").copy().reshape(len(x), 2048)
    raw = memory.inverse(torch.from_numpy(stored).to(device)).cpu().numpy()
    if not np.isfinite(raw).all() or not np.isfinite(stored).all():
        raise FloatingPointError("invalid representation")
    field = float(np.max(np.abs(raw - x)))
    if field >= 1e-8:
        raise ArithmeticError(f"inverse field discrepancy {field}")
    raw[:, 0, 0] = 0.0
    decoded = restore(raw, p[:, 0, 0])
    ticks = np.rint(decoded * 10000)
    if not np.array_equal(ticks, np.rint(p * 10000)):
        raise ArithmeticError("quote lattice changed")
    return stored, ticks, field, float(np.max(np.abs(decoded - p)))


def choose(gap):
    if not np.isfinite(gap).all():
        raise FloatingPointError("score")
    return np.where(abs(gap) < 1e-10, 0.5, (gap > 0).astype(float))


def unit(z):
    return z / np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-12)


def local_hit(values, targets):
    # [question, example/left/right, phase, address]
    v = unit(values - values.mean(-1, keepdims=True))
    g = (v[:, 0] * (v[:, 1] - v[:, 2])).sum(-1)
    return choose(g * (1 - 2 * targets[:, None]))


def exact_order(samples):
    # Strictly OHLC readback, no tolerance-dependent comparison of tied highs.
    high = samples[..., 1].argmax(-1)
    low = samples[..., 2].argmin(-1)
    if np.any(high == low):
        raise ValueError("ambiguous order")
    return high < low


def phase_addresses(panels):
    rows = panels["order"]
    start = panels["dev_start"][rows[:, 1:4]] - 15
    k = np.arange(16)[None, None, :]
    # Phase 0 is aligned, phase 15 is the earliest of the rolling windows.
    return start[:, :, None] + 15 - k, rows[:, 4:7, None] - 15 + k


def fixed_local(panels, bars):
    rows = panels["order"]
    starts, offsets = phase_addresses(panels)
    where = starts + offsets
    if (
        not np.all(where == where[:, :, :1])
        or np.any(offsets < 0)
        or np.any(offsets > 496)
    ):
        raise ValueError("address drift")
    raw = bars["x"][where[:, :, 0, None] + np.arange(16), :4]
    direction = exact_order(np.rint(raw * 10000))
    if not (
        np.all(direction[:, 1] != direction[:, 2])
        and np.all(direction[:, 0] == direction[np.arange(len(rows)), rows[:, 7] + 1])
    ):
        raise ValueError("truth error")
    path = np.log(raw[..., 3] / raw[..., :1, 0])
    step = np.diff(path, axis=-1, prepend=0.0)
    detrend = path - path[..., -1:] * np.arange(1, 17) / 16
    controls = {
        k: np.repeat(local_hit(a[:, :, None, :], rows[:, 7]), 16, axis=1)
        for k, a in [("close", path), ("move", step), ("detrended", detrend)]
    }

    # Ideal B coordinate with zero block offsets, same operation order as training.
    # The queried addresses span at most two blocks. The first starts >=16.
    j = offsets % 16
    left = starts + offsets - j
    data = bars["x"][left[..., None] + np.arange(-1, 32), 3]
    delta = 10000 * np.log1p(np.diff(data, axis=-1) / data[..., :-1])
    r = delta.reshape(*j.shape, 2, 16)
    teacher = np.arcsinh(np.cumsum(r - r.mean(-1, keepdims=True), axis=-1))
    teacher = (teacher - teacher.mean(-1, keepdims=True)).reshape(*j.shape, 32)
    selected = np.take_along_axis(teacher, j[..., None] + np.arange(16), axis=-1)
    controls["block_target"] = local_hit(selected, rows[:, 7])
    return controls


def slices(indices, size):
    for j in range(0, len(indices), size):
        yield slice(j, min(j + size, len(indices)))


def local_results(memory, panels, bars, log):
    starts, offsets = phase_addresses(panels)
    start, off = starts.ravel(), offsets.ravel()
    projection = np.empty((len(off), 16))
    order = np.empty(len(off), dtype=bool)
    for sl in slices(start, CFG["eval_batch"]):
        price = bars["x"][start[sl, None] + np.arange(512), :4]
        saved, ticks = record(memory, price, log)
        ix = off[sl, None] + np.arange(16)
        row = np.arange(len(saved))[:, None]
        z = saved.reshape(-1, 512, 4)[row, ix]
        projection[sl] = (z[..., 2] - z[..., 3]) * 0.5
        order[sl] = exact_order(ticks[row, ix])
    answers = order.reshape(starts.shape)
    labels = panels["order"][:, 7]
    if np.any(answers[:, 1] == answers[:, 2]) or np.any(
        answers[:, 0] != answers[np.arange(len(labels)), labels + 1]
    ):
        raise ArithmeticError("inverse rule answer")
    v = projection.reshape(*starts.shape, 16)
    return local_hit(v, labels), v


def record(memory, p, log):
    z, ticks, field, price = roundtrip(memory, p)
    log["windows"] += len(p)
    log["worst_field"] = max(log["worst_field"], field)
    log["worst_price"] = max(log["worst_price"], price)
    log["hash"].update(z.tobytes())
    return z, ticks


def read_views(z):
    g, b, u, d = z.reshape(len(z), 512, 4).transpose(2, 0, 1)
    return [
        z,
        (u + d) / np.sqrt(2),
        np.stack([g, b, (u - d) / np.sqrt(2)], axis=-1).reshape(len(z), -1),
    ]


def analytic(x):
    g, b, u, d = x.transpose(2, 0, 1)
    chunks = [[], [], []]
    for n in (8, 16, 32):
        y = (g + b).reshape(len(g), -1, n)
        for values, stack in zip(
            [
                y.mean(2),
                np.arcsinh(abs(b) + u + d).reshape(len(g), -1, n).mean(2),
                np.arcsinh(y.std(2)),
            ],
            chunks,
            strict=True,
        ):
            stack.append(unit(values - values.mean(1, keepdims=True)))
    v = [np.concatenate(group, 1) for group in chunks]
    return [np.concatenate(v, 1), *v]


def margins(features, triples):
    q, a, b = triples[:, 1:4].T
    return np.stack(
        [(v[q] * (v[a] - v[b])).sum(1) * (1 - 2 * triples[:, 4]) for v in features]
    )


def semantics(model, panels, bars, log, samples):
    # A single support-only choice for each task. Development truth is read
    # only after the projection indices have been locked.
    routes = {}
    scores = {}
    for part in ("cal", "dev"):
        ids = panels[part + "_start"]
        if model is None:
            x = np.concatenate(
                [
                    relative(bars["x"][ids[sl, None] + np.arange(512), :4])
                    for sl in slices(ids, 128)
                ]
            )
            views = analytic(x)
        else:
            z = np.empty((len(ids), 2048))
            for sl in slices(ids, CFG["eval_batch"]):
                q = bars["x"][ids[sl, None] + np.arange(512), :4]
                z[sl], _ = record(model, q, log)
            samples[part] = z[:8].copy()
            samples[part + "_ohlc"] = bars["x"][ids[:8, None] + np.arange(512), :4]
            views = read_views(z)
        vectors = [unit(a) for a in views]
        for task in TASKS:
            triples = panels[part + "_" + task]
            m = margins(vectors, triples)
            if part == "cal":
                if len(triples) != CFG["support"]:
                    raise ValueError("example count")
                routes[task] = int(1 + m[1:].mean(1).argmax())
                scores["support_" + task] = m
            else:
                scores[task] = choose(m[routes[task]])
                scores["direct_" + task] = choose(m[0])
                scores["views_" + task] = choose(m[1:])
    scores["both"] = scores["direction"] * scores["volatility"]
    return scores, routes


def summary(a):
    return {
        k: float(v.mean())
        for k, v in a.items()
        if k in (*TASKS, "both") or k.startswith("direct_")
    }


def evaluate(trial, bars, panels, review):
    if trial.step != trial.total:
        raise ValueError("terminal evaluation only")
    trial.verify()
    seed = trial.seed
    fork = extension(trial.base, seed)
    from .train import fingerprint

    if {fingerprint(fork)} != set(trial.shared["initial"].values()):
        raise ValueError("fork identity")
    models = {
        "zero": initialized(seed, trial.device).memory,
        "parent": trial.base.memory,
        "initial": fork.memory,
        **{k: trial.models[k].memory for k in ARMS},
    }
    scores = {}
    result = {}
    for name, model in models.items():
        print(f"Scoring {seed} {name}: all 16 phases and seven tasks", flush=True)
        model.eval()
        log = dict(windows=0, worst_field=0.0, worst_price=0.0, hash=hashlib.sha256())
        samples = {}
        local, projection = local_results(model, panels, bars, log)
        other, routes = semantics(model, panels, bars, log, samples)
        log["stored_sha256"] = log.pop("hash").hexdigest()
        log["fields"] = log["windows"] * 2048
        log["changed_quotes"] = 0
        log["inverse_order"] = 1.0
        scores[name] = dict(local=local, **other)
        result[name] = dict(
            accuracy=float(local.mean()),
            stable_correct=float(np.all(local == 1, axis=1).mean()),
            varying=float((np.ptp(local, axis=1) > 0).mean()),
            phases=local.mean(0).tolist(),
            readback=log,
            other=summary(other),
            routes=routes,
            weights=fingerprint(model),
        )
        archive(
            review / f"{seed}-{name}.npz",
            dict(**scores[name], local_projection=projection, **samples),
        )
    save(review / f"score-{seed}.json", result)
    return scores


def paired(delta, block):
    keys, idx = np.unique(block, return_inverse=True)
    count = np.bincount(idx)
    total = np.bincount(idx, weights=delta)
    rng = np.random.default_rng(527165)
    draws = rng.integers(len(keys), size=(CFG["draws"], len(keys)))
    boot = total[draws].sum(1) / count[draws].sum(1)
    return [float(delta.mean()), *np.quantile(boot, [0.025, 0.975]).tolist()]


def compare(a, b, panels):
    block = panels["order"][:, 0]
    x, y = a["local"], b["local"]
    gain = paired((x - y).mean(1), block)
    stable = paired(
        np.all(x == 1, 1).astype(float) - np.all(y == 1, 1).astype(float), block
    )
    other = {k: paired(a[k] - b[k], panels["dev_" + k][:, 0]) for k in TASKS}
    protects = all(
        other[k][0] >= -CFG["protection"] for k in ("direction", "volatility")
    )
    passed = gain[0] >= CFG["min_gain"] and gain[1] > 0 and stable[0] > 0 and protects
    return dict(
        mean=gain, all_correct=stable, other=other, protected=protects, passed=passed
    )


def fixed_scores(panels, bars, review):
    controls = fixed_local(panels, bars)
    second, routes = semantics(None, panels, bars, None, None)
    archive(review / "fixed.npz", {**controls, **second})
    save(
        review / "fixed.json",
        dict(
            local={k: float(v.mean()) for k, v in controls.items()},
            routes=routes,
            other=summary(second),
        ),
    )
    return controls, second


def decide(scores, controls, panels):
    if set(scores) != set(map(str, CFG["seeds"])):
        raise ValueError("Both seeds are required")
    fixed, second = controls
    report = {}
    for seed, models in scores.items():
        c = models["C"]
        report[str(seed)] = {
            k: compare(c, b, panels) for k, b in models.items() if k != "C"
        }
        for k, v in fixed.items():
            report[str(seed)][k] = compare(c, dict(local=v, **second), panels)
    research = all(t[k]["passed"] for t in report.values() for k in ("A", "B"))
    return dict(
        paired=report,
        scope="path_transfer_for_research" if research else "close_recipe",
        all_fixed_pass=research
        and all(t[k]["passed"] for t in report.values() for k in fixed),
        deployment=False,
        final_holdout=False,
    )
