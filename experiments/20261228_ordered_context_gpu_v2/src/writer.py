"""All learned content participates. One FP32 record, no parallel price stream."""

import math
import torch
from torch import nn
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


def teaching(x, spans, stats=None):
    """Train moments must travel with the fitted coefficients to every new window."""
    groups, moments = [], []
    if stats is not None and len(stats) != 2 * len(spans):
        raise ValueError("wrong target standardization")
    for n in spans:
        for v in position(x[:, -n:], x[:, -n:]):
            if stats is None:
                mu = v.mean(0)
                scale = (v - mu).square().mean().sqrt() * math.sqrt(
                    v.size(1) * 2 * len(spans)
                )
            else:
                mu, scale = stats[len(moments)]
            moments.append((mu, scale))
            groups.append((v - mu) / scale)
    y = torch.cat(groups, 1)
    if not torch.isfinite(y).all():
        raise ValueError("flat targets")
    return y, moments


def targets(x, spans):
    return teaching(x, spans)[0]


def position(query, ref):
    """Sorted prefix sum computes signed rank and L1 distance in O(n log n), CPU FP64."""
    assert query.device.type == ref.device.type == "cpu"
    rows = []
    for q, r in zip(query.split(256), ref.split(256), strict=True):
        q = q.double().flatten(1).contiguous()
        r = torch.sort(r.double().flatten(1), 1).values.contiguous()
        m = r.size(1)
        lower = torch.searchsorted(r, q)
        h = torch.searchsorted(r, q, right=True)
        p = nn.functional.pad(r.cumsum(1), (1, 0))
        d = ((2 * lower - m) * q + p[:, -1:] - 2 * p.gather(1, lower)).clamp_min(0) / m
        rows.append(torch.stack(((lower + h - m).double() / m, d), 0))
    return torch.cat(rows, 1).unbind()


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


def rate(epoch, horizon):
    assert 1 <= epoch <= horizon and horizon >= 2
    return CFG["min_lr"] + (CFG["lr"] - CFG["min_lr"]) * 0.5 * (
        1 + math.cos(math.pi * (epoch - 1) / (horizon - 1))
    )


def train_step(layer, opt, x, y, epoch, arm, horizon=None):
    assert arm in CFG["write"]
    lr = rate(epoch, CFG["epochs"] if horizon is None else horizon)
    opt.param_groups[0]["lr"] = lr
    opt.zero_grad(set_to_none=True)
    z = transform(x, layer.matrices()).float().double()
    z = z - z.mean(0)
    with torch.no_grad():
        w, info = ridge(z, y, CFG["ridge"])
    errors = (z @ w - y).square()
    widths = [n * 4 for n in CFG["training_spans"] for _ in (0, 1)]
    terms = (
        [float(h.detach().sum() / len(y)) for h in errors.split(widths, dim=1)]
        if sum(widths) == y.size(1)
        else []
    )
    error = errors.sum(1)
    loss = error.mean() + CFG["ridge"] * w.square().sum()
    loss.backward()
    grad = torch.stack([p.grad.double().norm() for p in layer.parameters()]).norm()
    if not (torch.isfinite(grad) and torch.isfinite(loss) and grad > 0):
        raise FloatingPointError("training gradient")
    if arm != "fixed":
        opt.step()
    return dict(
        step_before=epoch - 1,
        step_after=epoch if arm != "fixed" else 0,
        loss_before=float(loss.detach()),
        gradient_before=float(grad),
        six_before=terms,
        lr=lr,
        max_row_fraction_before=float(error.detach().amax() / error.detach().sum()),
        **info,
    )


def assignment(n, seed, arm):
    if arm != "shuffled":
        return torch.arange(n)
    p = torch.randperm(n, generator=torch.Generator().manual_seed(80000 + seed))
    y = torch.empty_like(p)
    y[p] = p.roll(1)
    assert (y != torch.arange(n)).all()
    return y
