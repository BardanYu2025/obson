"""A learned price plane and an oriented, interval-weighted write."""

import torch
import torch.nn.functional as F

from .net import legal


def rows(z):
    n = int(z[0, 0])
    assert z.ndim == 2 and z.size(1) == 4096 and (z[:, 0] == n).all() and 1 <= n <= 512
    return z[:, 8 : n * 8].reshape(len(z), n - 1, 8)


def affine(a, w):
    return F.pad(a, (0, 1), value=1.0) @ w


def calibrate(z, x):
    def fit(a, y):
        return torch.linalg.lstsq(
            F.pad(a.double(), (0, 1), value=1.0), y.double(), driver="gelsd"
        ).solution

    y = x.double() / z[:, 2:3, None].double()
    d = fit(rows(z).flatten(0, 1), y[:, 1:].flatten(0, 1))
    first = fit(z[:, 3:8], y[:, 0, 1:])
    assert torch.linalg.matrix_rank(d[:8]) == 4
    null = torch.linalg.qr(d[:8], mode="complete").Q[:, 4:]
    return {k: a.float() for k, a in dict(d=d, first=first, null=null).items()}


def quote(z, w):
    first = F.pad(affine(z[:, 3:8], w["first"]), (1, 0))
    return torch.cat([first[:, None], affine(rows(z), w["d"])], 1)


def decode(z, w):
    return legal(quote(z, w) * z[:, 2:3, None])


def frame(w):
    # Three directions orthogonal to the constant price vector, no fitted question.
    q = torch.eye(4, dtype=torch.float64) - 0.25
    return torch.linalg.qr(q[:, :3], mode="reduced").Q.float()


def store(z, w, k):
    """Save a discrete address and oriented within-candle contrasts. No scores."""
    r = rows(z)
    n = r.size(1) + 1
    if n <= 2:
        return z.clone()
    assert k.shape == (len(z),) and ((0 < k) & (k < n - 1)).all()
    delta = k[:, None] - torch.arange(1, n)[None]
    q = affine(r, w["d"])
    local = (q - q.mean(-1, keepdim=True)) @ frame(w)
    direction = delta.sign().float().unsqueeze(2)
    v = torch.cat([(delta == 0).float().unsqueeze(2), direction * local], 2)
    u = w["null"]
    out = z.clone()
    out[:, 8 : 8 * n] = (r + (v - r @ u) @ u.T).flatten(1)
    return out


def address(z, w):
    if rows(z).shape[1] < 2:
        raise ValueError("No interior bar")
    return (rows(z) @ w["null"][:, 0]).argmax(1) + 1


def directional(z, w):
    # One linear observation. Sum before minus sum after. First candle excluded.
    local = rows(z).double().sum(1) @ w["null"][:, 1:].double()
    basis = frame(w).double()
    return local @ (basis[3] - basis[0])


def shortlist(z, w):
    # Scan one projection of every row to obtain the index, not a claim of sublinear reads.
    k = address(z, w)
    r = rows(z)
    a = F.pad(affine(z[:, 3:8], w["first"]), (1, 0))
    b = affine(r[:, -1], w["d"])
    c = affine(r[torch.arange(len(r)), k - 1], w["d"])
    return k, torch.stack([a, c, b], 1)
