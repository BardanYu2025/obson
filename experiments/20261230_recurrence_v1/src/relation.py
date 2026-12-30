"""Pure functions. The two observations use disjoint bars."""

import numpy as np

COUNTS = (8, 16, 32)


def unit(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(norm > 1e-12, norm, 1.0)


def center(g):
    """Orthogonal projection onto symmetric hollow matrices with zero row sum."""
    n = g.shape[-1]
    if n < 4 or g.shape[-2] != n:
        raise ValueError("expected square with at least 4 vertices")
    mask = ~np.eye(n, dtype=bool)
    a = g * mask
    s = a.sum(-1, keepdims=True)
    return (
        a
        - (s + s.swapaxes(-1, -2)) / (n - 2)
        + s.sum(-2, keepdims=True) / ((n - 1) * (n - 2))
    ) * mask


def edges(g):
    i, j = np.triu_indices(g.shape[-1], 1)
    return unit(center(g)[..., i, j])


def remove_line(x):
    t = unit(np.linspace(-1.0, 1.0, x.shape[-1]))
    v = x - x.mean(-1, keepdims=True)
    return v - (v * t).sum(-1, keepdims=True) * t


def gram(a):
    return a @ a.swapaxes(-1, -2)


def source(log, n):
    # Visible minutes 1,3,...,511. Prices are log basis points before normalization.
    x = log[:, 0::2].reshape(len(log), n, -1, 4)
    mid = (x[..., 1] + x[..., 2]) / 2
    local = unit(remove_line(mid))
    rec = edges(gram(local))
    flow = unit(x[:, :, -1, 3] - x[:, :, 0, 0])
    strength = unit((x[..., 1] - x[..., 2]).sum(-1))
    curve = unit(np.linspace(-1.0, 1.0, local.shape[-1]) ** 2 - 1 / 3)
    bend = unit((local * curve).sum(-1))
    flat = mid.reshape(len(log), -1)
    full = x.reshape(len(log), -1, 4)
    return dict(
        relation=rec,
        local=unit(local.reshape(len(log), -1)),
        level=unit(remove_line(flat)),
        raw=unit((full - full[:, :1, :1]).reshape(len(log), -1)),
        flow=edges(gram(flow[..., None])),
        activity=edges(gram(strength[..., None])),
        bend=edges(gram(bend[..., None])),
        snippets=local,
    )


def held(log, n):
    # Other minutes 2,4,...,512. Compare ordinal changes of body centres.
    x = log[:, 1::2].reshape(len(log), n, -1, 4)
    r = remove_line((x[..., 0] + x[..., 3]) / 2)
    i, j = np.triu_indices(r.shape[-1], 1)
    diff = r[..., i] - r[..., j]
    ranks = unit(np.where(np.abs(diff) > 1e-10, np.sign(diff), 0.0))
    return edges(gram(ranks))


def compare(f):
    return np.einsum("bi,bji->bj", f[:, 0], f[:, 1:])


def scores(x, n, perm):
    q = x.reshape(-1, 512, 4)
    m = len(x)
    obs = source(q, n)
    u = obs.pop("snippets").reshape(m, 9, n, -1)
    s = {k: compare(v.reshape(m, 9, -1)) for k, v in obs.items()}
    for k in ("raw", "level", "local"):
        s[k + "_square"] = s[k] ** 2
    # The scalar product of local cross-window matches at every pair of times.
    v = np.einsum("bih,bjih->bji", u[:, 0], u[:, 1:])
    s["product"] = (v.sum(-1) ** 2 - (v * v).sum(-1)) / (n * (n - 1))
    g = gram(u)
    order = np.arange(n)
    shifted = (order + 1) % n
    g[:, 0] = g[:, 0][:, shifted][:, :, shifted]
    s["shift"] = compare(edges(g))
    mixed = u[np.arange(m)[:, None], 0, perm]
    g[:, 0] = gram(mixed)
    s["scramble"] = compare(edges(g))
    return s, compare(held(q, n).reshape(m, 9, -1))


def accuracy(predicted, answer):
    i, j = np.triu_indices(answer.shape[1], 1)

    def sign(a):
        d = a[:, i] - a[:, j]
        return np.where(abs(d) > 1e-10, np.sign(d), 0.0)

    return (1 + (sign(predicted) * sign(answer)).mean(axis=1)) / 2


def sideways(x):
    # Shared eligibility flag uses only visible odd-numbered bars.
    q = x[:, 0, 0::2]
    movement = q[:, :, 3] - np.concatenate([q[:, :1, 0], q[:, :-1, 3]], axis=1)
    e = np.linalg.norm(movement, axis=-1)
    multi = np.all(
        np.linalg.norm(movement.reshape(len(q), 4, -1), axis=-1) > 1e-10, axis=1
    )
    return multi & (np.abs(q[:, -1, 3] - q[:, 0, 0]) <= 0.5 * e)
