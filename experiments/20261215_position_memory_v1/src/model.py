"""Write once, then query a byte-limited memory without access to prices."""

import math
import torch
from torch import nn
from torch.nn import functional as F
from .identity import ROOT, read, CFG
from .operator import LAGS

BASE = read(ROOT / "configs/bases.json")


def factors(x):
    o, h, low, c = x.unbind(-1)
    return torch.stack(
        [
            h - torch.maximum(o, c),
            torch.relu(o - c),
            torch.minimum(o, c) - low,
            torch.relu(c - o),
        ],
        -1,
    )


def lag_fields(x):
    # Exact contributions at each separation. These are not the test range summaries.
    a = factors(x)
    prev = F.pad(a, (0, 0, 24, 0)).unfold(1, 25, 1)[..., :-1].flip(-1)
    cross = prev[:, :, ::2] * a[:, :, 1::2, None] - prev[:, :, 1::2] * a[:, :, ::2, None]
    high = x[:, :, 1]
    low = x[:, :, 2]
    hi = F.pad(high, (24, 0), value=-1e20).unfold(1, 25, 1)[:, :, :-1].flip(-1)
    lo = F.pad(low, (24, 0), value=1e20).unfold(1, 25, 1)[:, :, :-1].flip(-1)
    extent = torch.stack([hi - low[:, :, None], high[:, :, None] - lo], 2).relu()
    return cross, extent


def branch(n):
    out = nn.Sequential(nn.Linear(n, 96), nn.SiLU(), nn.Linear(96, 4))
    nn.init.zeros_(out[-1].weight)
    nn.init.zeros_(out[-1].bias)
    return out


@torch.no_grad()
def prepare_features(x):
    if x.ndim != 3 or x.shape[1:] != (512, 4):
        raise ValueError("Expected 512 log OHLC")
    signed, extent = lag_fields(x)
    dims = (len(x), 32, 4, 4, 2, 24)
    sub = signed.reshape(dims).sum(3)
    amp = extent.reshape(dims).amax(3)
    total = sub.sum(2)
    peak = amp.amax(2)
    return (total, torch.asinh(total / 5), torch.asinh((sub - total.unsqueeze(2) / 4) / 5)), (
        peak,
        peak.log1p(),
        amp.log1p() - peak.log1p().unsqueeze(2),
    )


class Memory(nn.Module):
    def __init__(self):
        super().__init__()
        self.order = branch(240)
        self.amplitude = branch(240)
        self.boundary = branch(11)
        for name in ("A", "V"):
            self.register_buffer(name, torch.tensor(BASE[name], dtype=torch.float32))
        self.register_buffer("lags", torch.tensor(LAGS) - 1)
        self.register_buffer("grid", torch.arange(1, 25))
        self.register_buffer("starts", torch.arange(0, 512, 16))

    def write(self, features, position):
        if type(position) is not bool:
            raise ValueError("Bad position gate")

        def correct(inputs, net):
            _, parent, sub = inputs
            # This gate is the ONLY difference between the two training arms.
            v = torch.cat([parent.unsqueeze(2), sub * float(position)], 2)
            return 0.25 * net(v.flatten(2)).tanh().reshape(len(v), 32, 2, 2)

        seq, amp = features
        order = torch.asinh((seq[0] @ self.V.T) / 5)
        scale = amp[0].cummax(-1).values.index_select(-1, self.lags).log1p() @ self.A.T
        state = torch.cat([order + correct(seq, self.order), scale + correct(amp, self.amplitude)], 2)
        return state.flatten(1).half()

    def encode(self, x, position):
        return self.write(prepare_features(x), position)

    def query(self, z, start, end, order_lag, amp_lag, edge=True):
        if z.dtype != torch.float16 or z.ndim != 2 or z.shape[1] != 256:
            raise ValueError("Only 512 bytes per window allowed")
        if not (
            0 <= start < end <= 512
            and end - start >= 71
            and 1 <= order_lag <= 24
            and 1 <= amp_lag <= 24
        ):
            raise ValueError("Unsupported address")
        m = z.float().reshape(-1, 32, 4, 2)
        p = self.starts
        stop = (p + 16).clamp(max=end)
        overlap = (stop[:, None] - torch.maximum(p[:, None], start + self.grid)).clamp(min=0) / 16
        coeff = (overlap * (self.grid <= order_lag)) @ self.V.T
        maximum = (p + 7 - start).clamp(max=amp_lag)
        valid = (maximum >= 1) & (p + 7 < end)
        logk = (maximum.clamp_min(1) / 8).log()

        def adjust(lag):
            if not edge:
                return 0
            offsets = torch.stack(
                [(start - p) / 16, (end - p) / 16, torch.full_like(p, lag) / 24], -1
            ).clamp(-2, 2)
            loc = torch.cat([m.flatten(2), offsets.expand(len(z), -1, -1)], -1)
            # Partial segments include those where only long lags cross the left cut.
            partial = (stop > start + 1) & (p < end) & ((p < start + lag) | (p + 16 > end))
            return 0.25 * self.boundary(loc).tanh() * partial[None, :, None]

        shared = adjust(order_lag)
        other = shared if order_lag == amp_lag else adjust(amp_lag)
        order = (5 * m[:, :, :2].sinh() * coeff[None, :, None, :]).sum(-1)
        size = m[:, :, 2:, 0] + m[:, :, 2:, 1] * logk[None, :, None]
        if edge:
            order = order + shared[:, :, :2] * (1 + order.abs())
            size = size + other[:, :, 2:]
        result = size.masked_fill(~valid[None, :, None], -torch.inf).amax(1)
        return order.sum(1), result.clamp(min=0, max=20)


def labels(q, device):
    return tuple(
        torch.tensor(v, device=device, dtype=dtype)
        for v, dtype in zip((q.signs, q.sizes, q.pairs), (torch.float32, torch.float32, torch.long))
    )


def losses(pred, target, length, lag):
    raw, logsize = pred
    signs, sizes, pairs = target
    logits = torch.asinh(raw / math.sqrt(length * lag))
    valid = signs != 0
    direction = ((F.softplus(-logits * signs) * valid).sum(0) / valid.sum(0).clamp_min(1)).mean()
    size = F.smooth_l1_loss(logsize, sizes.log1p())
    # Keep gradients through the query and both alternatives. No identity inputs.
    soft_sign = (logits / CFG["rank_temperature"]).tanh()
    a, b, c = (soft_sign.index_select(0, index) for index in pairs[:, :3].T)
    ranking = F.softplus(-pairs[:, 3:] * a * (b - c)).mean()
    return torch.stack([direction, size, ranking])
