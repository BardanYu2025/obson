"""Six differentiable routes for a synthetic connectivity check, not an optimizer."""

import torch
from torch import nn
from torch.nn import functional as F

from .model import PriceProbe, WIDTH, log_quotes

SCALES = (4, 8, 16)


def prototypes(z):
    # Test fixture layout: problem, support/query, class, shots, coordinate.
    if len(z) == 0 or len(z) % 12:
        raise ValueError("three balanced episodes")
    support, queries = z.reshape(3, 2, 2, -1, WIDTH).unbind(1)
    centers = F.normalize(support.mean(2), dim=-1)
    logits = torch.einsum("tcsd,tkd->tcsk", queries, centers) / 0.1
    labels = torch.arange(2, device=z.device)[None, :, None].expand(logits.shape[:-1])
    return F.cross_entropy(logits.flatten(0, 2), labels.flatten())


def similarity(a, b, allowed):
    if allowed.shape != (len(a), len(a)) or allowed.dtype != torch.bool:
        raise ValueError("allowed contrast pairs")
    if (
        not allowed.diagonal().all()
        or not torch.equal(allowed.T, allowed)
        or (allowed.sum(1) < 2).any()
    ):
        raise ValueError("missing positive or independent negative")
    logits = ((a @ b.T) / 0.1).masked_fill(~allowed, -torch.inf)
    labels = torch.arange(len(a), device=a.device)
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2


def margins(ohlc, length):
    prev, cur = ohlc.reshape(-1, 2 * length, 4).chunk(2, 1)
    high = prev[..., 1].amax(1, keepdim=True)
    low = prev[..., 2].amin(1, keepdim=True)
    return torch.stack(
        [cur[..., 1] - high, cur[..., 3] - high, low - cur[..., 2], low - cur[..., 3]],
        -1,
    )


def error(pred, true):
    return F.smooth_l1_loss(torch.asinh(pred), torch.asinh(true).to(pred))


class Signals(nn.Module):
    def __init__(self):
        super().__init__()
        self.price = PriceProbe()
        self.delta = nn.Linear(WIDTH, 6, bias=False)

    def forward(
        self, *, prev, now, masked, holes, fields, raw_ohlc, delta_truth, allowed
    ):
        # The caller supplies truth for scoring. Readout inputs are vectors only.
        if len(holes) != 2 or len(masked) != 2 or holes[0] == holes[1]:
            raise ValueError("two distinct masks required")
        if (
            fields.shape != (len(now), 512, 4)
            or raw_ohlc.shape != fields.shape
            or delta_truth.shape != (len(now), 6)
        ):
            raise ValueError("labels")
        if any(x.requires_grad for x in (fields, raw_ohlc, delta_truth)):
            raise ValueError("targets must not be trainable")
        predicted = self.price(now)
        path = log_quotes(predicted)
        content = (error(predicted, fields) + error(path, log_quotes(fields))) / 2
        delta = F.smooth_l1_loss(self.delta(now - prev), delta_truth)
        fills = []
        for z, (i, j) in zip(masked, holes, strict=True):
            if not 0 < i < j < 512:
                raise ValueError("hole")
            fills.append(error(self.price(z)[:, i:j], fields[:, i:j]))
        # Strict comparisons on original quotes avoid sign flips on equal levels.
        relation = torch.stack(
            [
                F.binary_cross_entropy_with_logits(
                    margins(path, s), (margins(raw_ohlc, s) > 0).to(path)
                )
                for s in SCALES
            ]
        ).mean()
        return dict(
            content=content,
            delta=delta,
            mask=torch.stack(fills).mean(),
            similarity=similarity(*masked, allowed),
            relations=relation,
            example=prototypes(now),
        )
