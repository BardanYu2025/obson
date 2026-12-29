"""Only a query can have variants. Evaluation truth and strata never enter the score."""

import numpy as np
import torch
from torch.nn import functional as F
from .identity import CFG, digest
from .data import triples

TRAIN = tuple(CFG["training_spans"])
TEST = tuple(CFG["transfer_spans"])
TASKS = ("bow", "order")


def prompts(q, n):
    """Log prices [B,512,4] -> six changes. Native q is always stored separately."""
    assert n % 2 == 0 and 0 < n <= q.size(1) and q.dtype == torch.float64
    past, a, b = q[:, :-n], q[:, -n : -n // 2], q[:, -n // 2 :]
    out = []
    for temporal in (False, True):

        def change(x):
            base = x[:, :1, :1]
            end = x[:, -1:, 3:]
            if temporal:
                return base + (x.flip(1)[:, :, [3, 1, 2, 0]] - end)
            return base + (end - x.flip(1)[:, :, [3, 2, 1, 0]])

        u, v = change(a), change(b)
        offset = u[:, -1:, 3:] - a[:, -1:, 3:]
        for i, j in ((a, v), (u, b + offset), (u, v + offset)):
            out.append(torch.cat((past, i, j), 1))
    return torch.stack(out, 1)


def coordinates(x, n):
    h = x[:, -n:].reshape(len(x), 2, n // 2, 4).mean(-1)
    h = h - h.mean(-1, keepdim=True)
    return F.normalize(
        torch.stack((h + h.flip(-1), h - h.flip(-1)), 1), dim=-1, eps=1.0e-5
    )


def kernel(a, b):
    return (a[:, :, 0].transpose(0, 1) @ b[:, :, 0].permute(1, 2, 0)) * (
        a[:, :, 1].transpose(0, 1) @ b[:, :, 1].permute(1, 2, 0)
    )


def schedule(seed):
    """Each stratum rotates through all six (span,role) pairs in six passes."""
    rng = np.random.default_rng(seed + 70000)
    pool = rng.permutation(24012).reshape(4002, 6)
    rows = []
    for epoch in range(CFG["epochs"]):
        use = np.delete(pool, [2 * epoch, 2 * epoch + 1], axis=0)
        cols = [rng.permutation(use[:, (j + epoch) % 6]) for j in range(6)]
        rows.append(np.stack(cols).reshape(3, 2, 125, 32).transpose(2, 0, 1, 3))
    out = np.stack(rows)
    assert out.shape == (24, 125, 3, 2, 32)
    assert all(np.unique(epoch).size == 24000 for epoch in out)
    counts = np.bincount(out.ravel(), minlength=24012)
    assert counts.min() == 23 and counts.max() == 24
    for i in range(3):
        for j in range(2):
            visits = np.bincount(out[:, :, i, j].ravel(), minlength=24012)
            assert visits.min() == 3 and visits.max() == 4
    return out.reshape(-1, 3, 2, 32).copy()


def labels(x, n):
    """Input log quotes [triples,3,512,4], no model access."""
    h = x[:, :, -n:].reshape(len(x), 3, 2, n // 2, 4)

    def at(y):
        m = y == y.max(-1, keepdims=True)
        return (m * np.arange(y.shape[-1])).sum(-1) / m.sum(-1)

    hi, lo = at(h[..., 1]), at(-h[..., 2])
    bow = 2 * h.mean((-1, -2)) - h[..., 0, 0] - h[..., -1, 3]
    bow[np.abs(bow) < 1.0e-13] = 0
    fact = np.stack([np.sign(bow), np.sign(lo - hi)], -1).prod(2)
    truth = np.where(fact[:, 1] * fact[:, 2] < 0, fact[:, 0] * fact[:, 1], 0)
    net = h[..., -1, 3] - h[..., 0, 0]
    vol = np.sqrt(np.mean(np.diff(h[..., 3], axis=-1) ** 2, axis=-1))
    gap = np.abs(h[..., 1:, 0] - h[..., :-1, 3]).mean(-1)
    direction = np.sign(net)
    baseline = direction[:, 0].prod(-1) * (
        direction[:, 1].prod(-1) - direction[:, 2].prod(-1)
    )
    equal = (direction[:, 1] == direction[:, 2]).all(-1)
    # Diagnostic distance, never a filter at inference. Values remain continuous.
    nuis = np.stack([net, vol, gap], -1)
    diff = np.abs(nuis[:, 1] - nuis[:, 2]).mean(1)
    scale = np.abs(nuis[:, 1:]).mean((1, 2))
    close = diff / np.maximum(scale, 1e-12)
    similarity = -np.linalg.norm(
        (nuis[:, 0:1] - nuis[:, 1:]) / np.maximum(scale[:, None, None], 1e-12), axis=2
    )
    return dict(
        truth=truth,
        equal=equal,
        net=baseline,
        dist=close,
        nuisance=similarity[:, 0] - similarity[:, 1],
        features=nuis,
    )


def extra(w):
    # A separate address-only panel: held-out example, two earlier seen products.
    rng = np.random.default_rng(17118)
    used = w.held.copy()
    rows = []
    for i in np.argsort(w.start, kind="stable"):
        if not w.held[i]:
            continue
        a = np.flatnonzero(~used & (w.end < w.start[i]))
        if len(a) < 2:
            continue
        j = int(rng.choice(a))
        b = a[(w.product[a] != w.product[j]) & (w.end[a] < w.start[j])]
        if not len(b):
            continue
        k = int(rng.choice(b))
        rows.append((i, j, k))
        used[[j, k]] = True
    return np.asarray(rows)


def board(w, supplement=False):
    ids = extra(w) if supplement else triples(w)
    assert len(np.unique(ids)) == ids.size and (supplement or len(ids) == 4286)
    assert (
        np.sort(w.product[ids], axis=1)[:, 1:]
        != np.sort(w.product[ids], axis=1)[:, :-1]
    ).all()
    assert np.all(w.start[ids[:, :-1]] > w.end[ids[:, 1:]])
    logs = np.log(w.price)
    groups = []
    for n in TEST:
        rows = [labels(logs[i], n) for i in np.array_split(ids, 32)]
        groups.append({k: np.concatenate([v[k] for v in rows]) for k in rows[0]})
    d = {k: np.stack([v[k] for v in groups], axis=1) for k in groups[0]}
    return dict(
        **d,
        ids=ids,
        held=w.held[ids[:, 0]],
        block=w.blocks[ids[:, 0]],
        product=w.product[ids[:, 0]],
        starts=w.start[ids],
        ends=w.end[ids],
        products=w.product[ids],
    )


def filters(b, kind):
    y = b["truth"][:, :, kind]
    valid = y != 0
    d = b["net"] * y
    return dict(
        all=valid,
        same=valid & b["equal"],
        tie=valid & (d == 0),
        misleading=valid & (d < 0),
        correct=valid & (d > 0),
        close=valid & b["equal"] & (b["dist"] <= 0.5).all(-1),
    )


def count(m, b):
    return dict(
        n=int(m.sum()),
        blocks=len(np.unique(b["block"][m])),
        products=len(np.unique(b["product"][m])),
    )


def support(b):
    info = {"triple_sha": digest(b["ids"].tolist()), "triples": len(b["ids"])}
    for k, kind in enumerate(TASKS):
        for name, in_scope in [("seen", ~b["held"]), ("held", b["held"])]:
            info[kind + "_" + name] = {
                key: [count(s & in_scope, b) for s in mask.T]
                for key, mask in filters(b, k).items()
            }
    return info


def eligible(rows):
    return all(
        i["n"] >= CFG["min_cells"]
        and i["blocks"] >= CFG["min_blocks"]
        and i["products"] >= CFG["min_products"]
        for i in rows
    )
