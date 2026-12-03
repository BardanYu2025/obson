"""Dense price-path supervision on past observed minute slots."""

import numpy as np
import torch
from torch.nn import functional as F


def eligible_slots(s):
    return np.flatnonzero(
        (s.period == 0)
        & (s.age > 0)
        & (s.age <= 64)
        & np.isfinite(s.target[:, 0])
        & np.isfinite(s.physical[:, :4]).all(1)
    )


def linked_pairs(times, lag):
    # Eligible slots are unique, sorted minute starts. Exactly lag elapsed minutes
    # across lag rows implies every intervening minute is present.
    return np.flatnonzero(times[lag:] - times[:-lag] == lag)


def log_ohlc(output):
    close, body, upper, lower = output[:, :4].unbind(1)
    opening = close - body
    return torch.stack(
        (
            opening,
            torch.maximum(opening, close) + upper,
            torch.minimum(opening, close) - lower,
            close,
        ),
        dim=1,
    )


def path_loss(output, s, idx, scales):
    if not len(idx):
        return output.sum() * 0
    price = log_ohlc(output)
    target = price.new_tensor(np.log(s.physical[idx, :4] / s.anchor))
    error = price - target
    normalized = error / scales[:4]
    loss = 0.5 * F.smooth_l1_loss(normalized, torch.zeros_like(normalized))
    for j, lag in enumerate((1, 4)):
        pairs = linked_pairs(s.geom[idx, 3], lag)
        if len(pairs):
            left = torch.as_tensor(pairs, device=price.device)
            change_error = (error[left + lag, 3] - error[left, 3]) / scales[4 + j]
            loss = loss + 0.25 * F.smooth_l1_loss(
                change_error, torch.zeros_like(change_error)
            )
    return loss


def fit_path_scales(corpus, count, seed):
    rng = np.random.default_rng(seed)
    levels, diffs = [], [[], []]
    for _ in range(count):
        sid, end = corpus.draw(0, 0, rng)
        shard = corpus.shard(sid)
        window = slice(max(0, end - 64), end)
        bars = shard.bars[0]["v"]
        raw = bars[window, :4]
        valid = np.isfinite(raw).all(1) & (shard.segment[window] == shard.segment[end])
        prices = np.log(raw[valid] / bars[end, 3])
        levels.append(prices)
        times = shard.time[window][valid]
        for j, lag in enumerate((1, 4)):
            left = linked_pairs(times, lag)
            diffs[j].append(prices[left + lag, 3] - prices[left, 3])
    columns = [*np.concatenate(levels).T, *(np.concatenate(v) for v in diffs)]
    if any(not len(v) or not np.isfinite(v).all() for v in columns):
        raise ValueError("Insufficient finite fitting support for dense price scales")
    return {
        "sd": [float(max(np.std(v), 1e-5)) for v in columns],
        "observations": [len(v) for v in columns],
        "split": 0,
        "seed": seed,
        "draws": count,
    }


def component_loss(output, s, idx, scales):
    """Explicit level supervision and signed up/flat/down supervision on the final path."""
    close = output[:, 0]
    zero = close.sum() * 0
    if not len(idx):
        return zero
    target = close.new_tensor(np.log(s.physical[idx, 3] / s.anchor))
    block = s.block[idx]
    complete = [
        np.flatnonzero(block == g)
        for g in range(4)
        if np.count_nonzero(block == g) == 16
    ]
    level = zero
    if complete:
        positions = torch.as_tensor(np.stack(complete), device=close.device)
        error = (close[positions] - target[positions]).mean(dim=1) / scales[3]
        level = F.smooth_l1_loss(error, torch.zeros_like(error))
    pair = linked_pairs(s.geom[idx, 3], 1)
    direction = zero
    if len(pair):
        left = torch.as_tensor(pair, device=close.device)
        step = (close[left + 1] - close[left]) / scales[4]
        # A flat move has the largest logit around zero. No sign taken on predictions.
        logits = torch.stack((-step, torch.full_like(step, 0.5), step), dim=-1)
        label = (1 + torch.sign(target[left + 1] - target[left])).long()
        # Avoid the CUDA NLLLoss reduction under strict deterministic execution.
        log_prob = logits.log_softmax(dim=-1)
        direction = -(log_prob * F.one_hot(label, num_classes=3)).sum(dim=-1).mean()
    return 0.25 * level + 0.15 * direction
