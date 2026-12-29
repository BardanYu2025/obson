"""All learned content participates. One FP32 record, no parallel price stream."""

import torch

from .identity import CFG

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


def write_record(record, params, linear=False):
    mean, rms, mats = params
    c = transform((record[:, 3:].double() - mean) / rms, mats, linear)
    return torch.cat((record[:, :3], c.float()), 1)


def recover_record(saved, params, linear=False):
    mean, rms, mats = params
    c = reverse(saved[:, 3:].double(), mats, linear) * rms + mean
    return torch.cat((saved[:, :3], c.float()), 1)


def ridge(x, y, penalty=None):
    """All rows contribute to the same FP64 normal equations. Inputs already centered."""
    h = x.T @ x / len(x)
    reg = h.diagonal().mean() * CFG["ridge"] if penalty is None else penalty
    h.diagonal().add_(reg)
    rhs = x.T @ y / len(y)
    factor = torch.linalg.cholesky(h)
    w = torch.cholesky_solve(rhs, factor)
    residual = float(((h @ w - rhs).norm() / rhs.norm().clamp_min(1e-24)).detach())
    bound = float((h.abs().sum(1).max() / reg).detach())
    if not (residual < 1e-7 and 0 < bound < 1e10):
        raise FloatingPointError((residual, bound))
    return w, dict(relative_residual=residual, condition_upper_bound=bound)
