"""Single-state original deployment route, including the fixed P3 projection."""

import torch
from .model import physical_output
from .path_loss import log_ohlc


def price_paths(parent, head, state, query, wall):
    conditioned = parent.condition(state)
    raw = head(conditioned, query)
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
