"""Per-endpoint importance normalization and one optimizer update for three tasks."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from .common import COEFS, DESCRIPTION_POOLS, HORIZONS, QUOTAS
from .views import sample, spans_for_mask
from .path_loss import eligible_slots, path_loss

GROUPS = ((0, 1), (2, 3, 4), (5, 6, 7, 8))


def query_weights(s):
    valid = np.isfinite(s.target).any(1) & ~s.current
    age = np.select((s.age <= 16, s.age <= 64), (0, 1), default=2)
    w = np.zeros(len(age))
    mass = np.array([0.4, 0.35, 0.25])
    for p in np.unique(s.period[valid]):
        part = (s.period == p) & valid
        counts = np.bincount(age[part], minlength=3)
        w[part] = mass[age[part]] / counts[age[part]] / mass[counts > 0].sum()
    if w.sum():
        w /= w.sum()
    return w


def field_coeff(z, current=False):
    weights = np.array([0.0, 0.5, 0.5]) if current else np.array([0.6, 0.2, 0.2])
    coeff = np.zeros(9)
    supported = np.array([np.any(z[list(group)] > 0) for group in GROUPS])
    weights *= supported
    if weights.sum():
        weights /= weights.sum()
    for group, weight in zip(GROUPS, weights):
        cols = [i for i in group if z[i] > 0]
        if cols:
            coeff[cols] = weight / len(cols)
    return coeff


def loss_rows(s, rng, task):
    valid = np.isfinite(s.target)
    if task == 1:
        idx = np.flatnonzero(s.hidden)
        z = valid[idx].mean(0)
        coef = np.broadcast_to(
            field_coeff(z) / np.where(z > 0, z, 1) / len(idx), (len(idx), 9)
        ).copy()
        return idx, coef, z
    w = query_weights(s)
    zp = w @ valid
    past = rng.choice(len(w), 64, p=w) if w.any() else np.empty(0, dtype=int)
    curr = np.flatnonzero(s.current & valid.any(1))
    zc = valid[curr].mean(0) if len(curr) else np.zeros(9)
    pc, cc = field_coeff(zp), field_coeff(zc, True)
    fraction = np.array([0.9 * bool(pc.any()), 0.1 * bool(cc.any())])
    fraction /= max(fraction.sum(), 1e-16)
    a = np.broadcast_to(
        fraction[0] * pc / np.where(zp > 0, zp, 1) / max(1, len(past)), (len(past), 9)
    )
    b = np.broadcast_to(
        fraction[1] * cc / np.where(zc > 0, zc, 1) / max(1, len(curr)), (len(curr), 9)
    )
    return np.r_[past, curr], np.vstack((a, b)), zp


def _requested(s, idx):
    prev = s.previous[idx]
    return np.r_[idx, prev[prev >= 0]]


def _terms(raw, s, idx, delta_scale):
    device = raw.device
    pred = raw[: len(idx)]
    prev = s.previous[idx]
    pos = torch.as_tensor(np.flatnonzero(prev >= 0), device=device)
    changes = torch.zeros_like(pred[:, 0]).index_copy(
        0, pos, pred[pos, 0] - raw[len(idx) :, 0]
    )
    pp = torch.as_tensor(s.period[idx], device=device)
    delta = torch.asinh((pred[:, 6].expm1() - pred[:, 5].expm1()) / delta_scale[pp])
    return torch.cat((pred[:, :1], changes[:, None], pred[:, 1:], delta[:, None]), 1)


def readings(model, z, s, idx):
    post, prior, expanded = model.read(
        z, s.query, s.period, s.current, s.block, s.slot, _requested(s, idx)
    )
    return (
        _terms(post, s, idx, model.delta),
        _terms(prior, s, idx, model.delta),
        expanded,
    )


def _description_losses(model, z, samples, horizons):
    columns = 6 * np.asarray(horizons)[:, None] + np.arange(6)
    raw = np.stack([s.desc[col] for s, col in zip(samples, columns)])
    if not np.isfinite(raw).all():
        raise ValueError("Description endpoint lacks its six horizon labels")
    col = torch.as_tensor(columns, device=z.device)
    target = (torch.as_tensor(raw, device=z.device) - model.d_mu[col]) / model.d_sd[col]
    predicted = model.describe(model.condition(z)).gather(1, col)
    return F.smooth_l1_loss(predicted.double(), target, reduction="none").mean(1)


def example_loss(model, s, task, rng, horizon_index=2):
    z = model.encode(s)
    if task == 2:
        return _description_losses(model, z, [s], [horizon_index])[0], {}
    return history_loss(model, z, s, task, rng)


def _history_error(model, post, expanded, s, idx, coef, support):
    pred = _terms(post, s, idx, model.delta)
    device = pred.device
    truth = torch.as_tensor(s.target[idx], device=device)
    ok = torch.isfinite(truth)
    delta = (
        torch.where(ok, pred - torch.nan_to_num(truth), 0.0)
        / model.y_sd[torch.as_tensor(s.period[idx], device=device)]
    )
    elem = F.smooth_l1_loss(delta, torch.zeros_like(delta), reduction="none")
    return (elem * torch.as_tensor(coef, device=device)).sum(), {
        "f": s.facts[:, 4].sum(),
        "queries": len(idx),
        "expanded": expanded,
        "hits": np.isfinite(s.target[idx]).sum(0),
        "support": support,
    }


def history_loss(model, z, s, task, rng):
    idx, coef, support = loss_rows(s, rng, task)
    post, _, expanded = model.read(
        z, s.query, s.period, s.current, s.block, s.slot, _requested(s, idx)
    )
    return _history_error(model, post, expanded, s, idx, coef, support)


def batch_losses(model, samples, tasks, generators, horizons, path_scales=None):
    """Same independently drawn endpoints and losses, with one encoder pass per microbatch."""
    if len(samples) == 1 and path_scales is None:
        return [example_loss(model, samples[0], tasks[0], generators[0], horizons[0])]
    z = model.encode(samples)
    result = [None] * len(samples)
    hist = [i for i, t in enumerate(tasks) if t < 2]
    if hist:
        rows = [loss_rows(samples[i], generators[i], tasks[i]) for i in hist]
        tables, original_counts, extra_slots = [], [], []
        for i, (idx, _, _) in zip(hist, rows):
            s = samples[i]
            original = _requested(s, idx)
            extra = (
                eligible_slots(s)
                if path_scales is not None and tasks[i] == 0
                else np.empty(0, dtype=int)
            )
            original_counts.append(len(original))
            extra_slots.append(extra)
            tables.append(
                (s.query, s.period, s.current, s.block, s.slot, np.r_[original, extra])
            )
        decoded = model.read_ragged(z[hist], tables)
        for i, (post, _, expanded), params, n, extra in zip(
            hist, decoded, rows, original_counts, extra_slots
        ):
            base, info = _history_error(model, post[:n], expanded, samples[i], *params)
            if path_scales is not None and tasks[i] == 0:
                auxiliary = path_loss(post[n:], samples[i], extra, path_scales)
                info["path_auxiliary"] = auxiliary.detach()
                info["path_slots"] = len(extra)
                base = base + auxiliary
            result[i] = base, info
    desc = [i for i, t in enumerate(tasks) if t == 2]
    if desc:
        losses = _description_losses(
            model, z[desc], [samples[i] for i in desc], [horizons[i] for i in desc]
        )
        for i, loss in zip(desc, losses.unbind()):
            result[i] = (loss, {})
    return result


def optimizer(model, lr=0.0002):
    decay, keep = [], []
    for name, p in model.named_parameters():
        (decay if p.ndim >= 2 else keep).append(p)
    # The 1-D terminal token is a learned embedding, not a bias.
    keep = [p for p in keep if p is not model.encoder.terminal]
    decay.append(model.encoder.terminal)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": 0.01},
            {"params": keep, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
        foreach=False,
    )


def rate(step, total, peak=0.0002):
    warm = max(1, round(0.05 * total))
    if step <= warm:
        return peak * step / warm
    phi = (step - warm) / max(1, total - warm)
    return peak * (0.1 + 0.9 * (1 + math.cos(math.pi * phi)) / 2)


def update(
    model,
    opt,
    corpus,
    stats,
    seed,
    step,
    total,
    quotas=QUOTAS,
    measure_gradients=False,
    microbatch=1,
    path_scales=None,
    adjacent_backward=None,
    peak_lr=0.0002,
    aux_peak_lr=0.0002,
):
    for group in opt.param_groups:
        group["lr"] = rate(
            step, total, aux_peak_lr if group.get("adjacent_head") else peak_lr
        )
    opt.zero_grad(set_to_none=True)
    losses = np.zeros(3)
    auxiliary_terms = []
    dense_slots = 0
    hits = np.zeros((2, 9), int)
    miss = np.zeros(9)
    expansion = np.zeros((2, 3))
    exposure = []
    horizon_ids = [(step - 1 + n) % 3 for n in range(quotas[2])]
    counts = np.bincount(horizon_ids, minlength=3)
    horizon_losses = np.zeros(3)
    # The diagnostic changes only reduction order and also saves full CPU gradients.
    if type(microbatch) is not int or microbatch < 1:
        raise ValueError("Microbatch must be a positive integer")
    schedule = [(n, t) for n in range(max(quotas)) for t in range(3) if n < quotas[t]]
    parameters = list(model.parameters())
    task_grads = []
    batches = [schedule]
    if measure_gradients:
        # Separate gradient sums only for the diagnostic, using the same sampled questions.
        batches = [[item for item in schedule if item[1] == task] for task in range(3)]
        before = [p.detach().cpu().clone() for p in parameters]
        participating = set()
    for batch in batches:
        for start in range(0, len(batch), microbatch):
            group = batch[start : start + microbatch]
            samples, generators, horizons, tasks, records, weights = (
                [],
                [],
                [],
                [],
                [],
                [],
            )
            for n, task in group:
                rng = np.random.default_rng(
                    np.random.SeedSequence([seed, step, task, n])
                )
                h = horizon_ids[n] if task == 2 else 0
                pool = DESCRIPTION_POOLS[h] if task == 2 else task
                sid, row = corpus.draw(0, pool, rng)
                sh = corpus.shard(sid)
                hidden = spans_for_mask(sh, row, rng) if task == 1 else ()
                samples.append(sample(sh, row, stats, hidden))
                generators.append(rng)
                horizons.append(h)
                tasks.append(task)
                records.append([task, sid, row])
                weights.append(
                    1 / (np.count_nonzero(counts) * counts[h])
                    if task == 2
                    else 1 / quotas[task]
                )
            outputs = batch_losses(
                model, samples, tasks, generators, horizons, path_scales
            )
            terms = torch.stack([v for v, _ in outputs])
            values = terms.detach().cpu().numpy()
            if not np.isfinite(values).all():
                raise FloatingPointError(
                    f"Nonfinite task/source/row: {records[np.flatnonzero(~np.isfinite(values))[0]]}"
                )
            weighted = [COEFS[t] * w for t, w in zip(tasks, weights)]
            (terms * terms.new_tensor(weighted)).sum().backward()
            exposure.extend(records)
            for task, h, weight, (_, info), value in zip(
                tasks, horizons, weights, outputs, values
            ):
                losses[task] += value * weight
                if "path_auxiliary" in info:
                    auxiliary_terms.append(info["path_auxiliary"] * weight)
                    dense_slots += info["path_slots"]
                if task == 2:
                    horizon_losses[h] += value / counts[h]
                else:
                    hits[task] += info["hits"]
                    expansion[task] += [info["f"], info["queries"], info["expanded"]]
                    if task == 0:
                        miss += (1 - info["support"]).clip(0, 1) ** 64 / quotas[task]
            del outputs, terms
        if measure_gradients:
            participating.update(id(p) for p in parameters if p.grad is not None)
            cumulative = [
                (
                    p.grad.detach().cpu().clone()
                    if p.grad is not None
                    else torch.zeros_like(p, device="cpu")
                )
                for p in parameters
            ]
            task_grads.append(cumulative)
            opt.zero_grad(set_to_none=True)
    if measure_gradients:
        for parameter, parts in zip(parameters, zip(*task_grads)):
            if id(parameter) in participating:
                parameter.grad = sum(parts).to(parameter.device)
    adjacent_report = {}
    if adjacent_backward is not None:
        if measure_gradients:
            raise ValueError("Use the separate adjacent gradient audit")
        adjacent_report = adjacent_backward()
        adjacent_report["aux_head_gradient_norm"] = torch.nn.utils.clip_grad_norm_(
            model.delta_head.parameters(), 1.0, error_if_nonfinite=True
        ).item()
    norms = [
        torch.nn.utils.clip_grad_norm_(
            m.parameters(), 1.0, error_if_nonfinite=True
        ).item()
        for m in (model.encoder, model.history, model.describe)
    ]
    opt.step()
    diagnostic = {}
    if measure_gradients:

        def dot(lhs, rhs):
            return sum(
                float(torch.dot(a.flatten().double(), b.flatten().double()))
                for a, b in zip(lhs, rhs)
            )

        delta = [p.detach().cpu() - old for p, old in zip(parameters, before)]
        encoder_ids = {id(p) for p in model.encoder.parameters()}
        encoder_grads = [
            [g for p, g in zip(parameters, task) if id(p) in encoder_ids]
            for task in task_grads
        ]
        diagnostic = {
            "encoder_gradient_gram": [
                [dot(a, b) for b in encoder_grads] for a in encoder_grads
            ],
            "weighted_gradient_gram": [
                [dot(a, b) for b in task_grads] for a in task_grads
            ],
            "weighted_gradient_dot_actual_delta": [dot(g, delta) for g in task_grads],
        }
    return {
        **diagnostic,
        **adjacent_report,
        "loss": losses.tolist(),
        "path_auxiliary": torch.stack(auxiliary_terms).sum().item()
        if auxiliary_terms
        else 0.0,
        "path_slots": dense_slots,
        "step": step,
        "microbatch": microbatch,
        "lr": rate(step, total, peak_lr),
        "grad_norms_E_D_A": norms,
        "exposure": exposure,
        "description_horizon_minutes": [HORIZONS[h] for h in horizon_ids],
        "description_counts": counts.tolist(),
        "description_loss_by_horizon": horizon_losses.tolist(),
        "field_hits": hits.tolist(),
        "past_field_miss_probability": miss.tolist(),
        "blocks_queries_expanded": expansion.tolist(),
    }
