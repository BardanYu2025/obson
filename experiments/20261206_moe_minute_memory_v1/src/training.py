"""An exact mixed-task update with recomputed microbatches and full-step statistics."""

import functools
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .common import identity
from .data import example, tensor_batch

TASKS = ("delta", "similar", "mask", "desc")


def draw_step(corpus, stats, seed, step, count=16):
    items = {
        kind: [example(corpus, stats, seed, step, kind, n) for n in range(count)]
        for kind in TASKS
    }
    signature = identity([s.address for part in items.values() for s in part])
    return items, signature


def huber(x):
    return F.smooth_l1_loss(x, torch.zeros_like(x), reduction="none")


def masked_mean(values, mask):
    # Return one value per endpoint. Unsupported terms keep zero gradient.
    mask = mask.expand_as(values)
    axes = tuple(range(1, values.ndim))
    return values.masked_fill(~mask, 0).sum(axes) / mask.sum(axes).clamp_min(1)


def candle_shape(price):
    o, h, l, c = price.unbind(-1)
    return torch.stack((c - o, h - torch.maximum(o, c), torch.minimum(o, c) - l), -1)


def targets(samples, device):
    def get(field):
        return torch.as_tensor(
            np.stack([getattr(s, field) for s in samples]), device=device
        )

    return {
        name: get(name)
        for name in (
            "truth",
            "clean",
            "hidden",
            "wall",
            "anchor",
            "tick",
            "newest",
            "previous_anchor",
            "desc",
            "horizon",
        )
    }


def turn_log_probabilities(moves):
    leg = torch.stack((-moves, torch.full_like(moves, 0.5), moves), -1).log_softmax(-1)
    left, right = leg[:, :-1], leg[:, 1:]
    peak = left[..., 2] + right[..., 0]
    valley = left[..., 0] + right[..., 2]
    # The other seven ordered leg pairs form the third class. Summing in
    # log space preserves gradients even when the model confidently draws the reverse turn.
    other_pairs = ((0, 0), (0, 1), (1, 0), (1, 1), (1, 2), (2, 1), (2, 2))
    other = torch.logsumexp(
        torch.stack([left[..., i] + right[..., j] for i, j in other_pairs], -1), -1
    )
    return torch.stack((other, peak, valley), -1)


def minute_order_loss(pred_moves, actual_moves, valid_triple, age_weights):
    """Score the worse leg of each triple, balancing four true path types per age band."""
    # Each move is in contract ticks. A correctly drawn nonflat leg gets a half-tick
    # margin; a flat leg has a quarter-tick dead band, below the evaluation threshold.
    leg = torch.where(
        actual_moves == 0,
        (pred_moves.abs() - 0.25).relu(),
        (0.5 - actual_moves.sign() * pred_moves).relu(),
    )
    error = huber(torch.maximum(leg[:, :-1], leg[:, 1:]))
    left, right = actual_moves[:, :-1].sign(), actual_moves[:, 1:].sign()
    types = torch.stack(
        (
            (left > 0) & (right < 0),
            (left < 0) & (right > 0),
            (left * right) > 0,
            (left * right) == 0,
        ),
        dim=-1,
    )
    # Column 0 is the triple with center at historical slot 1, age 63.
    valid = types & valid_triple[..., None]
    total = error.new_zeros(len(error))
    mass = torch.zeros_like(total)
    for slots, weight in zip(
        (slice(0, 31), slice(31, 47), slice(47, 62)), age_weights, strict=True
    ):
        present = valid[:, slots]
        count = present.sum(1)
        means = (error[:, slots, None] * present).sum(1) / count.clamp_min(1)
        classes = (count > 0).sum(-1)
        total = total + weight * means.sum(-1) / classes.clamp_min(1)
        mass = mass + weight * (classes > 0)
    return total / mass.clamp_min(1e-12)


def price_loss(model, z, query, y, stats, kind):
    logs, quantity = model.decode(z, query)
    anchor = y["anchor"][:, None, None]
    tick = y["tick"][:, None, None]
    truth = y["truth"]
    available = y["clean"]
    if kind == "mask":
        available = available & y["hidden"]
    mask = available[:, :, None]
    raw = truth[:, :, :4]
    # Fill first, before log / division. Never propagate NaN through an inactive target.
    safe = torch.where(mask, raw, anchor)
    pred = anchor * logs.exp()
    price = masked_mean(huber((pred - safe) / tick), mask)
    shape = masked_mean(huber((candle_shape(pred) - candle_shape(safe)) / tick), mask)
    q = truth[:, :, 4:7]
    qmask = mask & q.isfinite()
    target = (q.nan_to_num().clamp_min(0).log1p() - stats["y_mu"][0, 5:8]) / stats[
        "y_sd"
    ][0, 5:8]
    volume = masked_mean(huber(quantity - target), qmask)
    base = price + 0.25 * shape + 0.1 * volume
    if kind == "mask":
        return base
    close, true_close = pred[:, :, 3], safe[:, :, 3]
    error = (close - true_close) / tick[:, :, 0]
    diffs = []
    for lag in (1, 4):
        linked = (y["wall"][:, lag:] - y["wall"][:, :-lag] == lag) & available.unfold(
            1, lag + 1, 1
        ).all(-1)
        diffs.append(masked_mean(huber(error[:, lag:] - error[:, :-lag]), linked))
    level_error = (
        (logs[:, :, 3] - (true_close / anchor[:, :, 0]).log())
        .reshape(-1, 4, 16)
        .mean(-1)
    )
    level = masked_mean(
        huber(level_error / stats["price_scale"]), available.reshape(-1, 4, 16).all(-1)
    )
    v = close.diff(dim=1) / tick[:, :, 0]
    logprob = turn_log_probabilities(v)
    moves = true_close.diff(dim=1).sign()
    labels = ((moves[:, :-1] > 0) & (moves[:, 1:] < 0)).long() + 2 * (
        (moves[:, :-1] < 0) & (moves[:, 1:] > 0)
    ).long()
    valid = available.unfold(1, 3, 1).all(-1) & (
        y["wall"][:, 2:] - y["wall"][:, :-2] == 2
    )
    ce = (
        -logprob.gather(-1, labels[:, :, None]).squeeze(-1)
        * stats["class_weights"][labels]
    )
    turns = masked_mean(ce, valid)
    if stats.get("order_weight", 0.0):
        base = base + stats["order_weight"] * minute_order_loss(
            v, true_close.diff(dim=1) / tick[:, :, 0], valid, stats["age_weights"]
        )
    return base + 0.25 * (diffs[0] + diffs[1]) / 2 + 0.25 * level + 0.15 * turns


def difference_loss(model, z, prior, y):
    v = model.innovation(z[:, 288:384] - prior[:, 288:384]).double()
    close, body = v[:, 0] * 0.002, v[:, 1] * 0.002
    opening = close - body
    prices = torch.stack(
        (
            opening,
            torch.maximum(opening, close) + 0.001 * v[:, 2].square(),
            torch.minimum(opening, close) - 0.001 * v[:, 3].square(),
            close,
        ),
        -1,
    ).exp()
    return huber(
        (prices * y["previous_anchor"][:, None] - y["newest"]) / y["tick"][:, None]
    ).mean(-1)


def micro_terms(model, stats, kind, step, count, batch, y):
    z, router = model.encode(batch)
    n = len(y["anchor"])
    primary = z[:n]
    semantic = z.new_empty((0, 128))
    if kind == "desc":
        col = 6 * y["horizon"][:, None] + torch.arange(6, device=z.device)
        label = y["desc"].gather(1, col)
        if not torch.isfinite(label).all():
            raise ValueError("Missing registered description labels")
        label = (label - stats["d_mu"][col]) / stats["d_sd"][col]
        prediction = model.description(model.global_features(z)).gather(1, col)
        counts = torch.bincount(
            (torch.arange(count, device=z.device) + step - 1) % 3, minlength=3
        )
        loss = (
            0.10
            * (huber(prediction - label).mean(1) / counts[y["horizon"]]).sum()
            / min(3, count)
        )
    else:
        values = price_loss(model, primary, batch["query"][:n], y, stats, kind)
        if kind == "mask":
            loss = 0.25 * values.sum() / count
        else:
            loss = values.sum() / (2 * count)
            if kind == "delta":
                loss = (
                    loss + 0.1 * difference_loss(model, primary, z[n:], y).sum() / count
                )
            else:
                semantic = z[:, 160:288]
                loss = (
                    loss
                    + 0.1
                    * (1 - F.cosine_similarity(semantic[:n], semantic[n:])).sum()
                    / count
                )
    return loss, semantic, router


def make_optimizer(model):
    decay = [p for p in model.parameters() if p.ndim >= 2]
    other = [p for p in model.parameters() if p.ndim < 2]
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.01}, {"params": other, "weight_decay": 0}],
        lr=0.0002,
        betas=(0.9, 0.95),
        foreach=False,
    )


def update(model, opt, items, stats, step, design, micro, device):
    start = time.monotonic()
    if not design["parent_step"] < step <= design["steps"]:
        raise ValueError(f"Update outside continuation budget: {step}")
    for group in opt.param_groups:
        group["lr"] = design["continuation_lr"]
    opt.zero_grad(set_to_none=True)
    left, right, routes, parts = [], [], [], []
    count = len(items["delta"])
    for kind in TASKS:
        subtotal = 0
        for begin in range(0, count, micro):
            examples = items[kind][begin : begin + micro]
            views = [s.primary for s in examples] + [
                s.other for s in examples if s.other is not None
            ]
            batch = tensor_batch(views, device)
            y = targets(examples, device)
            func = functools.partial(micro_terms, model, stats, kind, step, count)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda" and stats["bf16"],
            ):
                loss, sem, route = checkpoint(
                    func, batch, y, use_reentrant=False, preserve_rng_state=False
                )
            subtotal = subtotal + loss
            routes.append(route)
            if kind == "similar":
                a, b = sem.chunk(2)
                left.append(a)
                right.append(b)
        parts.append(subtotal)
    variance = (
        sum(
            F.relu(1 - (torch.cat(side).var(0, unbiased=False) + 1e-4).sqrt()).mean()
            for side in (left, right)
        )
        / 2
    )
    routing = torch.stack(routes).sum(0)
    freq, prob = routing.split(4, dim=1)
    tokens = (freq.sum(1, keepdim=True) / 2).clamp_min(1)
    balance = 4 * ((freq / (2 * tokens)).detach() * (prob / tokens)).sum(1).mean()
    loss = torch.stack(parts).sum() + 0.01 * variance + 0.01 * balance
    if not torch.isfinite(loss):
        raise FloatingPointError(f"Nonfinite objective at step {step}")
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0, error_if_nonfinite=True, foreach=False
    )
    opt.step()
    return {
        "parts": [float(p.detach()) for p in parts],
        "loss": float(loss.detach()),
        "grad": float(grad),
        "variance": float(variance.detach()),
        "load": freq.detach().cpu().tolist(),
        "seconds": time.monotonic() - start,
    }


def device_stats(stats, settings, device):
    out = {
        k: torch.as_tensor(v, device=device, dtype=torch.float64)
        for k, v in stats.items()
    }
    out["class_weights"] = torch.tensor(
        settings["turn_class_weights"], device=device, dtype=torch.float64
    )
    out["price_scale"] = settings["price_scale"]
    out["bf16"] = (
        device.type == "cuda"
        and torch.cuda.get_device_capability(device)[0] >= 8
        and torch.cuda.is_bf16_supported()
    )
    return out
