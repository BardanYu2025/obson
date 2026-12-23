"""Frozen mathematical test operator on one head. Last row queries all earlier rows."""

import numpy as np
from .identity import CFG


def increment(x, mode):
    assert mode in ("signed", "bounded")
    if mode == "bounded":
        x = x / np.sqrt(1 + (x * x).mean(axis=-1, keepdims=True))
    assert x.ndim == 2 and len(x) >= 1
    k, q = x[:-1], x[-1]
    if not len(k):
        return np.zeros_like(x), np.zeros(1)
    plus, minus = q + k, q - k
    a = np.sqrt(1 + (plus * plus).sum(1))
    b = np.sqrt(1 + (minus * minus).sum(1))
    # Same as (a-b)/2 without subtracting nearly equal norms.
    scores = np.r_[2 * (k @ q) / (a + b), 0.0]
    t = np.tanh(scores - scores.mean())
    r = t - t.mean()
    w = r[:-1]
    left = plus / a[:, None]
    right = minus / b[:, None]
    dq = (w[:, None] * (left - right)).sum(0) * 0.5
    dq /= len(k)
    dk = w[:, None] * (left + right) * 0.5
    return CFG["coefficient"] * np.vstack((dk, dq)), r


def move(x, mode):
    return x + increment(x, mode)[0]


def solve(y, mode):
    # Existence check only. A future learned decoder does not get this solver.
    x = y.copy()
    for t in range(CFG["iterations"]):
        z = y - increment(x, mode)[0]
        if np.max(np.abs(z - x)) < 1e-13:
            return z, t + 1
        x = z
    return x, CFG["iterations"]


def store(p, f, mode):
    from .frame import features

    a, v = f
    y = move(features(p), mode)
    n = len(p)
    assert n <= len(a)
    m = np.einsum("rk,rk->r", a[:n].T @ y[::-1], v)
    return np.r_[float(n), p[0, 0], m]


def read(z, f, mode):
    from .frame import quote

    a, v = f
    n = int(z[0])
    assert n == z[0] and 0 < n <= len(a) and len(z) == a.shape[1] + 2 and z[1] > 0
    y = (a[:n] @ (v * z[2:, None]))[::-1]
    x, t = solve(y, mode)
    return quote(x, z[1]), t


def derivatives(x, mode):
    """Independent autodiff via the potential, no analytic derivative here."""
    import torch

    raw = torch.from_numpy(x)

    def potential(x):
        q, k = x[-1], x[:-1]

        def phi(v):
            return (1 + v.square().sum(-1)).sqrt()

        score = (phi(q + k) - phi(q - k)) * 0.5
        s = torch.cat((score, q.new_zeros(1)))
        z = s - s.mean()
        return torch.logsumexp(torch.stack((z, -z)), dim=0).sum()

    metric = torch.ones_like(raw)
    metric[-1, :] = max(len(x) - 1, 1)

    def act(u):
        # Differentiate the score potential with respect to its argument, not the unscaled residual row.
        t = (
            u
            if mode == "signed"
            else u / torch.sqrt(1 + u.square().mean(-1, keepdim=True))
        )
        grad = torch.autograd.grad(potential(t), t, create_graph=True)[0]
        return CFG["coefficient"] * grad / metric

    grad = act(raw.clone().requires_grad_(True)).detach().numpy()
    jac = (
        torch.autograd.functional.jacobian(act, raw, vectorize=True)
        .reshape(x.size, x.size)
        .numpy()
    )
    w = metric.numpy().reshape(-1) ** 0.5
    df = np.eye(x.size) + jac * w[:, None] / w[None, :]
    sv = np.linalg.svd(df, compute_uv=False)
    return dict(
        error=float(abs(grad - increment(x, mode)[0]).max()),
        minimum=float(sv.min()),
        maximum=float(sv.max()),
    )
