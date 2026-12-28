"""Post-training curves. No updates, new labels or validation rows in the write solve."""

import numpy as np
import torch
from .identity import CFG, save, digest
from .writer import assignment, teaching, ridge, transform, reverse
from .data import quotes
from .train import read_snapshot, params
from .questions import labels, paired, probe, report
from .prices import original_prices, price_gate, signal_score


def panels(w, records, dev, moments=None):
    q, _, raw = quotes(w)
    raw = torch.nn.functional.pad(raw, (0, records.shape[1] - 3 - raw.shape[1]))
    y, stats = teaching(q, CFG["training_spans"], moments)
    return (torch.from_numpy(records[:, 3:]).to(dev), raw.to(dev), y.to(dev)), stats


def written(records, raw, arm, p):
    mu, rms, mats = p
    x = ((raw if arm == "raw_trained" else records).double() - mu) / rms
    return transform(x, mats).float().double()


def taught_scores(train_z, dev_z, y, truth, ids, groups):
    """One training-only readout. Destination targets always use the original true order."""
    avg = train_z.mean(0)
    a = train_z - avg
    offset = y.mean(0)
    t = (y - offset).index_select(0, ids)
    weight, solver = ridge(a, t, CFG["ridge"])
    widths = [n * 4 for n in CFG["training_spans"] for _ in (0, 1)]

    def losses(e):
        return torch.stack([s.square().sum(1) for s in e.split(widths, 1)], 1)

    train = losses(a @ weight - t).mean(0)
    residual = losses((dev_z - avg) @ weight + offset - truth).cpu().numpy()
    regularizer = float(CFG["ridge"] * weight.square().sum())
    if not np.isfinite(residual).all() or not torch.isfinite(train).all():
        raise FloatingPointError("same questions")
    val = {}
    for name, mask in groups.items():
        v = residual[mask].mean(0)
        val[name] = dict(n=int(mask.sum()), error=float(v.sum()), six=v.tolist())
    return dict(
        training=dict(
            objective=float(train.sum()) + regularizer,
            error=float(train.sum()),
            six=train.tolist(),
            penalty=regularizer,
        ),
        new_windows=val,
        solver=solver,
    ), residual


def groups(w):
    return {"all": np.ones(len(w), bool), "seen": ~w.held, "held": w.held}


def fresh_scores(x, h, y, t, w, samples, legacy):
    """Every diagnostic uses the very same windows, including the small fits."""
    results, rows = probe(x, h, y, t, w, full=False)
    result = {name: results[name] for name in groups(w)}
    result["legacy_2048"] = report(rows[legacy])
    result["solver"] = results["solver"]
    result["read_n"] = {str(len(x)): {"full": {k: results[k] for k in groups(w)}}}
    for draw, sizes in samples.items():
        for n, idx in sizes.items():
            a = torch.as_tensor(idx, dtype=torch.long)
            use = {key: val.index_select(0, a) for key, val in y.items()}
            scores, _ = probe(
                x.index_select(0, a.to(x.device)), h, use, t, w, full=False
            )
            result["read_n"].setdefault(n, {})[draw] = {k: scores[k] for k in groups(w)}
    return result, rows


def price_trace(net, price_panel, signals, p):
    cells = signal_score(net, signals, p)
    price = price_gate(net, price_panel, p)["trace"]
    return dict(
        signal_cells=cells,
        all_cells_pass=all(v["passed"] for v in cells.values()),
        worst_wick_ticks=max(v["max_change_ticks"] for v in cells.values()),
        # A sampled trajectory for explanation. The full formal gates remain separate.
        price=price,
    )


def movement(old, new):
    return float((new - old).norm() / old.norm().clamp_min(1e-24))


def geometry(state, mats, initial, train_z, reference):
    # The spread of R pivots is a warning, not a spectral condition number.
    pivots = [
        (q.T @ w.double()).diagonal().abs()
        for w, (q, _) in zip(state["weights"].to(train_z.device), mats, strict=True)
    ]
    if any((d <= 0).any() for d in pivots):
        raise FloatingPointError("rank deficient QR")
    return dict(
        min_abs_pivot=[float(d.min()) for d in pivots],
        pivot_ratio=[float(d.max() / d.min()) for d in pivots],
        axis_relative_to_start=[
            movement(a[0], b[0]) for a, b in zip(initial, mats, strict=True)
        ],
        bias_norm=[float(b.norm()) for q, b in mats],
        record_relative_to_start=movement(reference, train_z),
    )


def intervals(x, group):
    ids, g = np.unique(group, return_inverse=True)
    sample = np.random.default_rng(51717).multinomial(
        len(ids), np.ones(len(ids)) / len(ids), CFG["bootstrap"]
    )
    sums = sample @ np.bincount(g, weights=x)
    counts = sample @ np.bincount(g)
    return np.quantile(sums / counts, [0.025, 0.975]).tolist()


def contrast(first, last, w):
    """Paired differences on identical windows, never used for selecting the endpoint."""
    c, y = first
    d, t = last
    out = {}
    for k, m in groups(w).items():
        # Same six terms summed per window. Zero-denominator edge cases stay explicit.
        u = float(y[m].sum(1).mean())
        v = float(t[m].sum(1).mean())
        out[k] = dict(
            decrease_time_ci95=intervals((y[m] - t[m]).sum(1), w.blocks[m]),
            decrease_product_ci95=intervals((y[m] - t[m]).sum(1), w.product[m]),
            before=u,
            after=v,
            relative_decrease=1 - v / u if u else None,
            time=paired(d[m], c[m], w.blocks[m]),
            product=paired(d[m], c[m], w.product[m]),
        )
    return out


@torch.no_grad()
def curves(
    folder,
    train_w,
    train_records,
    fit_w,
    fit_records,
    w,
    dev_records,
    runs,
    norms,
    dev,
    samples,
    net,
    signals,
):
    (x, raw, y), stats = panels(train_w, train_records, dev)
    (h, raw2, t), _ = panels(w, dev_records, dev, stats)
    read = torch.from_numpy(fit_records[:, 3:]).to(dev)
    raw_read = quotes(fit_w)[2]
    raw_read = torch.nn.functional.pad(
        raw_read, (0, read.size(1) - raw_read.size(1))
    ).to(dev)
    novel, test = labels(fit_w, False), labels(w, False)
    subsets = groups(w)
    legacy = np.random.default_rng(4011).permutation(len(w))[:2048]
    eligible = np.flatnonzero(w.tick > 0)
    ids = np.random.default_rng(4015).permutation(eligible)[:256]
    if not len(ids):
        raise ValueError("price curve requires quoted windows")
    price_panel = {
        "trace": (w.take(ids), dev_records[ids], original_prices(net, dev_records[ids]))
    }
    output = dict(
        price_rows=digest(ids.tolist()),
        legacy_rows=digest(legacy.tolist()),
        six=[
            str(n) + "_" + a
            for n in CFG["training_spans"]
            for a in ("rank", "distance")
        ],
        contrasts={},
        long={},
        short={},
        static={},
    )
    for k in ("original", "raw", "rotation"):
        if k == "original":
            i, j = read, h
        elif k == "raw":
            i, j = raw_read, raw2
        else:
            mu, rms, mats = norms["fixed"]
            i, j = [
                transform((a.double() - mu) / rms, mats, True).float()
                for a in (read, h)
            ]
        output["static"][k] = fresh_scores(i, j, novel, test, w, samples, legacy)[0]
    comparisons = {}
    for schedule in ("long", "short"):
        steps = CFG["curve" if schedule == "long" else "short_curve"]
        for arm in CFG["write"]:
            if arm == "fixed" and schedule == "short":
                continue
            run = runs[schedule][arm]
            order = assignment(len(x), run["seed"], arm).to(dev)
            track = output[schedule][arm] = {}
            for step in [0] if arm == "fixed" else steps:
                print("Curves", schedule, arm, step, flush=True)
                checkpoint = folder / schedule / arm / f"axis-{step}.pt"
                state = read_snapshot(checkpoint, run, step)
                p = params(state, norms[arm][:2], dev)
                train_z = written(x, raw, arm, p)
                test_z = written(h, raw2, arm, p)
                fit_z = written(read, raw_read, arm, p)
                if step == 0:
                    initial = p[-1]
                    reference = train_z
                post, residual = taught_scores(train_z, test_z, y, t, order, subsets)
                if step < len(run["history"]):
                    reference_loss = run["history"][step]["loss_before"]
                    if not np.isclose(
                        reference_loss,
                        post["training"]["objective"],
                        rtol=1e-8,
                        atol=1e-10,
                    ):
                        raise ValueError("snapshot and training loss disagree")
                row, by_window = fresh_scores(
                    fit_z, test_z, novel, test, w, samples, legacy
                )
                restored = reverse(test_z, p[-1]) * p[1] + p[0]
                original = (raw2 if arm == "raw_trained" else h).double()
                relative = float(
                    (
                        (restored - original).norm(dim=1)
                        / original.norm(dim=1).clamp_min(1e-15)
                    ).max()
                )
                point = dict(
                    step_after=step,
                    same=post,
                    transfer=row,
                    optimizer_before_update=run["history"][step - 1] if step else None,
                    geometry=geometry(state, p[-1], initial, train_z, reference),
                    inverse_relative=relative,
                )
                if arm != "raw_trained":
                    point["preservation"] = price_trace(net, price_panel, signals, p)
                if step in (CFG["short_epochs"], CFG["curve"][-2], CFG["epochs"]):
                    comparisons[schedule, arm, step] = (by_window, residual)
                track[str(step)] = point
                save(folder / schedule / arm / "trajectory.json", track)
    # A static arm has identical points on either schedule. Never count reuses as new trials.
    output["static"]["fixed"] = output["long"].pop("fixed")["0"]
    for arm in CFG["write"]:
        if arm == "fixed":
            continue
        at96 = comparisons["long", arm, CFG["short_epochs"]]
        output["contrasts"][arm] = dict(
            schedule_equal_steps=contrast(
                comparisons["short", arm, CFG["short_epochs"]], at96, w
            ),
            continuation=contrast(at96, comparisons["long", arm, CFG["epochs"]], w),
            final_interval=contrast(
                comparisons["long", arm, CFG["curve"][-2]],
                comparisons["long", arm, CFG["epochs"]],
                w,
            ),
        )
    save(folder / "curves.json", output)
    return output
