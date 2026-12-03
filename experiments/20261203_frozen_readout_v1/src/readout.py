"""Two OHLC readouts of the same stored state. The only switch is temporal interaction."""

import torch
import torch.nn.functional as F

from .model import Decoder, physical_output
from .path_loss import log_ohlc


def time_segments(wall):
    breaks = wall[:, 1:] - wall[:, :-1] != 1
    return F.pad(breaks.long().cumsum(1), (1, 0))


class PathReadout(Decoder):
    def __init__(self, dim, width, mode):
        super().__init__(dim, width)
        if mode not in ("point", "joint") or width % 4:
            raise ValueError("Expected point/joint and four equal head groups")
        self.mode = mode

    def forward(self, state, query, wall):
        if self.mode == "point":
            return super().forward(state, query)
        # Parameter-matched content attention, with four fixed temporal distance scales.
        # Every slot always sees itself. Sessions on opposite sides of a break cannot mix.
        segment = time_segments(wall)
        allowed = segment[:, :, None] == segment[:, None, :]
        distance = (wall[:, :, None] - wall[:, None, :]).abs().to(query.dtype)
        bias = (
            -distance[:, None] / query.new_tensor([1, 4, 16, 64])[None, :, None, None]
        )
        u = self.query(query)
        for block in self.blocks:
            gain, shift = block.cond(state)[:, None].chunk(2, -1)
            local = (1 + gain) * block.norm(u) + shift
            b, n, h = local.shape
            v = local.reshape(b, n, 4, h // 4).transpose(1, 2)
            keys = F.normalize(v, dim=-1, eps=1e-6)
            scores = 4 * (keys @ keys.transpose(-1, -2)) + bias
            weights = scores.masked_fill(~allowed[:, None], -torch.inf).softmax(-1)
            context = (weights @ v).transpose(1, 2).reshape(b, n, h)
            u = u + block.ff((local + context) * 0.5)
        return self.out(u)


def price_paths(parent, head, state, query, wall):
    conditioned = parent.condition(state)
    raw = (
        head(conditioned, query, wall)
        if isinstance(head, PathReadout)
        else head(conditioned, query)
    )
    b, slots, fields = raw.shape
    if slots != 64:
        raise ValueError(
            "Expected four complete 16-slot blocks ordered oldest to newest"
        )
    period = torch.zeros(b * slots, dtype=torch.long, device=raw.device)
    read = physical_output(
        raw.reshape(-1, fields), period, period.bool(), parent.y_mu, parent.y_sd
    )
    direct = log_ohlc(read).reshape(b, slots, 4)
    if parent.arm == "P2":
        return direct, direct
    # In chronological order the block IDs of ages 64..1 are 3,2,1,0.
    facts = state[:, :160].reshape(b, 32, 5)[:, :4].flip([1]).double()
    close = read[:, 0].reshape(b, 4, 16)
    shift = (facts[:, :, :2] - close @ parent.basis) @ parent.basis.T
    shift = torch.where(facts[:, :, 4:5] > 0, shift, 0.0)
    return direct + shift.reshape(b, slots, 1), direct


def reconstruction_loss(log_price, truth, anchor, wall, scales):
    target = (truth / anchor[:, None, None]).log()
    err = log_price - target
    scaled = err / scales[:4]
    loss = 0.5 * F.smooth_l1_loss(scaled, torch.zeros_like(scaled))
    for j, lag in enumerate((1, 4)):
        valid = (wall[:, lag:] - wall[:, :-lag]) == lag
        delta = (err[:, lag:, 3] - err[:, :-lag, 3]) / scales[4 + j]
        elem = F.smooth_l1_loss(delta, torch.zeros_like(delta), reduction="none")
        loss = loss + 0.25 * ((elem * valid).sum(1) / valid.sum(1).clamp_min(1)).mean()
    return loss
