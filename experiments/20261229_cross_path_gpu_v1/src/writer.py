"""All learned content participates. One FP32 record, no parallel price stream."""

import math
import torch
from torch import nn


K = 1 / 3


def chart(t):
    return t + K * t * (t / ((t.square() + 1).sqrt() + 1))


def inv(y):
    w = y + K
    a = K * (w.square() + 1 - K * K).sqrt()
    return torch.where(
        w >= 0, y * ((y + 2 * K) / torch.where(w >= 0, w + a, 1)), (w - a) / (1 - K * K)
    )


def orth(w):
    q, r = torch.linalg.qr(w.double())
    return q * torch.where(r.diagonal() < 0, -1.0, 1.0)


class Axis(nn.Module):
    def __init__(self, n, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed + 60000)
        self.weights = nn.Parameter(torch.randn(2, n, n, generator=g) / math.sqrt(n))
        self.bias = nn.Parameter(torch.zeros(2, n))

    @torch.no_grad()
    def initialize(self):
        # Avoid a nearly singular unconstrained QR parameter at initialization.
        for w in self.weights.unbind():
            w.copy_(orth(w))

    def matrices(self):
        return [
            (orth(w), b.double()) for w, b in zip(self.weights, self.bias, strict=True)
        ]


def transform(x, mats, linear=False):
    for q, b in mats:
        x = x @ q
        if not linear:
            x = chart(x - b) - chart(-b)
    return x


def reverse(z, mats, linear=False):
    for q, b in reversed(mats):
        if not linear:
            z = inv(z + chart(-b)) + b
        z = z @ q.T
    return z


def standardize(x):
    x = x.double()
    mean = x.mean(0)
    rms = (x - mean).square().mean().sqrt()
    if not torch.isfinite(rms) or rms <= 0:
        raise ValueError("degenerate training inputs")
    return mean, rms


def write_record(record, params, linear=False):
    mean, rms, mats = params
    c = transform((record[:, 3:].double() - mean) / rms, mats, linear)
    return torch.cat((record[:, :3], c.float()), 1)


def recover_record(saved, params, linear=False):
    mean, rms, mats = params
    c = reverse(saved[:, 3:].double(), mats, linear) * rms + mean
    return torch.cat((saved[:, :3], c.float()), 1)


def reconstructed(z, model, params):
    """Public reader. No prior code vector, raw input or per-window statistics outside z."""
    from .inference import decode, device, validate

    validate(z)
    with torch.no_grad():
        old = recover_record(torch.from_numpy(z).to(device(model)), params)
        return decode(model, old.cpu().numpy())
