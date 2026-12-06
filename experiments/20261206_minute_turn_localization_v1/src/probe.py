"""Identical diagnostic readers; only the availability of aligned token vectors differs."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .frozen import CFG


class Reader(nn.Module):
    def __init__(self, bank, state_only=False):
        super().__init__()
        for k, axes in (("z", (0,)), ("h", (0, 1))):
            if k == "h" and state_only:
                std, mean = self.z_sd, self.z_mean
            else:
                std, mean = torch.std_mean(bank[k], dim=axes, unbiased=False)
            self.register_buffer(k + "_mean", mean)
            self.register_buffer(k + "_sd", std.clamp_min(1e-4))
        self.global_path = nn.Sequential(
            nn.Linear(768, 256), nn.GELU(), nn.Linear(256, 64 * 16)
        )
        self.token = nn.Linear(768, 64)
        self.read = nn.Sequential(
            nn.Linear(16 + 64 + 10 + 4, 96),
            nn.GELU(),
            nn.Linear(96, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.read[-1].weight)
        nn.init.zeros_(self.read[-1].bias)

    def forward(self, z, h, query, base, anchor, tick):
        gz = ((z - self.z_mean) / self.z_sd).clamp(-12, 12)
        global_path = self.global_path(gz).reshape(len(z), 64, 16)
        # Even the state-only arm uses both parameter branches, with the same widths.
        tokens = (
            gz[:, None].expand(-1, 64, -1)
            if h is None
            else ((h - self.h_mean) / self.h_sd).clamp(-12, 12)
        )
        context = torch.asinh(
            (base - anchor[:, None, None]) / tick[:, None, None]
        ).float()
        info = torch.cat((global_path, self.token(tokens), query, context), dim=-1)
        return self.read(info).squeeze(-1).double()


def shifted_indices(wall):
    """Misalign only within the same chronological 16-slot block and continuous session."""
    result = np.broadcast_to(np.arange(64), wall.shape).copy()
    for row, times in zip(result, wall):
        breaks = (
            np.flatnonzero((np.diff(times) != 1) | (np.arange(1, 64) % 16 == 0)) + 1
        )
        for segment in np.split(np.arange(64), breaks):
            row[segment] = np.roll(segment, len(segment) // 2)
    return result


def outputs(model, bank, ix, mode):
    z, q, b, a, t = (bank[k][ix] for k in ("z", "query", "base", "anchor", "tick"))
    h = None
    if mode != "state":
        h = bank["h"][ix]
        if mode == "misaligned":
            perm = bank["misaligned"][ix]
            h = torch.gather(h, 1, perm[:, :, None].expand_as(h))
    delta = model(z, h, q, b, a, t)
    # Positive per-minute factor preserves all four price orderings and relative candle shape.
    return b * torch.exp((delta * t[:, None] / a[:, None]).clamp(-1, 1))[:, :, None]


def objective(price, truth, tick, wall):
    err = (price - truth) / tick[:, None, None]
    close = err[:, :, 3]
    moves = price[:, :, 3].double().diff() / tick[:, None]
    actual = truth[:, :, 3].double().diff() / tick[:, None]
    linked = wall.diff() == 1
    zero = torch.zeros_like(err)
    level = F.smooth_l1_loss(err, zero)

    def avg(values, mask):
        return values.masked_fill(~mask, 0).sum() / mask.sum().clamp_min(1)

    slope = avg(
        F.smooth_l1_loss(close.diff(), torch.zeros_like(moves), reduction="none"),
        linked,
    )
    good = linked[:, :-1] & linked[:, 1:]
    pos, neg = actual > 0, actual < 0
    peak, valley = pos[:, :-1] & neg[:, 1:], neg[:, :-1] & pos[:, 1:]
    # Score peak, valley and other from both legs. Half-tick amplitude is scored separately.
    logp = torch.stack((-moves, torch.full_like(moves, 0.5), moves), -1).log_softmax(-1)
    pair = logp[:, :-1, :, None] + logp[:, 1:, None, :]
    other = torch.tensor([0, 1, 3, 4, 5, 7, 8], device=price.device)
    rest = pair.flatten(-2).index_select(-1, other).logsumexp(-1)
    selected = torch.where(
        peak, pair[:, :, 2, 0], torch.where(valley, pair[:, :, 0, 2], rest)
    )
    return level + 0.5 * slope + 0.5 * avg(-selected, good)


def fit_reader(bank, mode, device, steps=None, batch=None):
    steps = CFG["steps"] if steps is None else steps
    batch = CFG["batch"] if batch is None else batch
    torch.manual_seed(CFG["probe_seed"])
    model = Reader(bank, state_only=(mode == "state")).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    rng = np.random.default_rng(CFG["probe_seed"])
    trace = []
    for step in range(steps):
        ix = torch.as_tensor(
            rng.choice(len(bank["z"]), batch, replace=False), device=device
        )
        price = outputs(model, bank, ix, mode)
        loss = objective(price, bank["truth"][ix], bank["tick"][ix], bank["wall"][ix])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step == 0 or (step + 1) % 128 == 0 or step + 1 == steps:
            trace.append([step + 1, float(loss.detach())])
    return model.eval(), trace


@torch.no_grad()
def predict(model, bank, mode):
    chunks = []
    for ix in torch.arange(len(bank["z"]), device=bank["z"].device).split(32):
        chunks.append(outputs(model, bank, ix, mode).cpu().numpy())
    return np.concatenate(chunks)
