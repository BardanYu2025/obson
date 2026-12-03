"""Only the gradient route from neighbouring learned states differs between recipes."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .views import sample


def chain_prices(shard, end, split, length=4):
    first = end - length
    if first < 0 or end >= len(shard.time):
        return None
    sl = slice(first, end + 1)
    bars = shard.bars[0][sl]
    flags = shard.flags[sl]
    values = bars["v"][:, :4]
    if not (
        len(bars) == length + 1
        and np.array_equal(bars["b"], np.arange(first, end + 1))
        and np.all(bars["a"] == bars["b"])
        and np.all(flags[:, 0] == split)
        and flags[:, 1].all()
        and np.all(np.diff(shard.time[sl]) == 1)
        and np.all(shard.segment[sl] == shard.segment[end])
        and bars["link"][1:].all()
        and np.isfinite(values).all()
        and (values > 0).all()
    ):
        return None
    return values


def coordinates(prices):
    o, h, low, c = prices[1:].T
    return np.stack(
        [
            np.log(o / prices[:-1, 3]),
            np.log(c / o),
            np.log(h / np.maximum(o, c)),
            np.log(np.minimum(o, c) / low),
        ],
        axis=1,
    )


def restore_ohlc(previous, coords):
    o = previous * np.exp(coords[:, 0])
    c = o * np.exp(coords[:, 1])
    return np.stack(
        [
            o,
            np.maximum(o, c) * np.exp(coords[:, 2]),
            np.minimum(o, c) * np.exp(-coords[:, 3]),
            c,
        ],
        axis=1,
    )


class DeltaHead(nn.Module):
    def __init__(self, dim, width, active, fixed):
        super().__init__()
        self.register_buffer("active", torch.tensor(active, dtype=torch.bool))
        self.register_buffer("fixed", torch.tensor(fixed, dtype=torch.float32))
        self.net = nn.Sequential(nn.Linear(dim, width), nn.GELU(), nn.Linear(width, 4))

    def forward(self, change):
        y = self.net(change)
        return torch.where(
            self.active, torch.cat((y[:, :2], F.softplus(y[:, 2:])), 1), self.fixed
        )


def chain_forward(model, corpus, stats, address, split, scales, coupled):
    sid, end = address
    sh = corpus.shard(sid)
    prices = chain_prices(sh, end, split)
    if prices is None:
        raise ValueError(f"Ineligible adjacent chain {address} in split {split}")
    # Each prefix constructs its own windows, calendar, warm-up and anchored features.
    samples = [sample(sh, t, stats) for t in range(end - 4, end + 1)]
    with torch.set_grad_enabled(torch.is_grad_enabled() and coupled):
        z = model.encode(samples)
    learned = z if model.arm == "P2" else z[:, 160:]
    prediction = model.delta_head(learned[1:] - learned[:-1]).double()
    target = torch.as_tensor(coordinates(prices), device=z.device) / scales
    return (
        F.smooth_l1_loss(
            prediction[:, model.delta_head.active], target[:, model.delta_head.active]
        ),
        prediction * scales,
        prices,
    )


def backward_chains(
    model, corpus, stats, addresses, scales, coupled, coefficient, audit=False
):
    if not addresses:
        raise ValueError("Missing auxiliary chains")
    total = 0.0
    terminal_norms = []
    for address in addresses:
        loss, _, _ = chain_forward(model, corpus, stats, address, 0, scales, coupled)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite adjacent loss")
        term = loss * (coefficient / len(addresses))
        if audit:
            g = torch.autograd.grad(
                term, model.encoder.terminal, allow_unused=True, retain_graph=True
            )[0]
            terminal_norms.append(0.0 if g is None else g.norm().item())
        term.backward()
        total += loss.item() / len(addresses)
    return {"aux_loss": total, "aux_terminal_gradient_norms": terminal_norms}
