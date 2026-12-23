"""A fitted readout for repeated closes. No exchange grid or labels at prediction."""

import numpy as np
import torch


def calibrate(raw, length, true):
    # Negative predictions are impossible for positive exponential prices.
    # Use correctly reported full rows only. No tuning on intervention or turn labels.
    keep = length == true.size(1)
    change = (1e4 * raw[keep, :, 3].log().diff(dim=1)).abs().numpy().ravel()
    flat = (true[keep, :, 3].diff(dim=1) == 0).numpy().ravel()
    if not flat.any() or flat.all():
        return dict(cut=None, rows=int(keep.sum()))
    assert np.isfinite(change).all()
    order = change.argsort(kind="stable")
    v = change[order]
    f = flat[order]
    # Maximize TPR-FPR, grouping exactly tied scores; allow no links.
    count = f.astype(np.int64).cumsum()
    score = count * len(f) - np.arange(1, len(f) + 1, dtype=np.int64) * count[-1]
    last = np.r_[v[1:] > v[:-1], True]
    best = max(0, int(score[last].max()))
    cut = float(v[last & (score == best)][0]) if best else -1.0
    return dict(
        cut=cut,
        rows=int(keep.sum()),
        flat=int(flat.sum()),
        moving=int((~flat).sum()),
        balanced=0.5 + 0.5 * best / (int(flat.sum()) * int((~flat).sum())),
    )


def pool_close(raw, cut):
    if cut < 0:
        return raw
    c = raw[..., 3]
    log = c.log()
    linked = log.diff(dim=1).abs() * 1e4 <= cut
    index = torch.cat(
        (torch.zeros_like(c[:, :1], dtype=torch.long), (~linked).long().cumsum(1)), 1
    )
    count = torch.zeros_like(c).scatter_add_(1, index, torch.ones_like(c))
    total = torch.zeros_like(c).scatter_add_(1, index, log.nan_to_num())
    avg = (total / count.clamp_min(1)).gather(1, index)
    new = torch.where(count.gather(1, index) > 1, avg.exp(), c)
    # Translate the entire candle by one log shift. Assign close explicitly to
    # prevent cancellation noise on an equal segment; maintain H/L ordering.
    y = raw * (new / c)[..., None]
    y[..., 3] = new
    y[..., 1] = torch.maximum(y[..., 1], new)
    y[..., 2] = torch.minimum(y[..., 2], new)
    return y
