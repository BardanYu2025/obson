"""Trace the unmodified encoder and its linear write, never pass hidden states to the decoder."""

import numpy as np
import torch
from .identity import CFG
from .model import relative
from .inference import matrices, device, state_bytes, validate, batch

LAYERS = ["input", "local", *[f"block{i + 1}" for i in range(6)], "content"]
COLS = ["norm", "early", "late", "joint", "ratio", "outside_fraction", "resolved"]
SIGNS = np.array([1, -1, -1, 1])


def quad(t):
    a, b, c, d = t.unbind(0)
    return (d - c) - (b - a)


def stats(h, sites):
    # each row is an independent 2 x 2 edit, in 00,01,10,11 order
    t = h.to(torch.float64).reshape(4, len(sites), *h.shape[1:])

    def length(v):
        return torch.linalg.vector_norm(v.flatten(1), dim=1)

    base = length(t[0])
    u = (length(t[2] - t[0]) + length(t[3] - t[1])) / 2
    v = (length(t[1] - t[0]) + length(t[3] - t[2])) / 2
    d = quad(t)
    size = length(d)
    away = torch.zeros_like(size)
    if d.ndim == 3:
        power = d.square().sum(2)
        total = power.sum(1)
        own = power.gather(1, sites).sum(1)
        away = ((total - own) / total.clamp_min(1.0e-30)).clamp(0.0, 1.0)
    return torch.stack(
        (
            base,
            u,
            v,
            size,
            size / (u + v).clamp_min(1.0e-30),
            away,
            (size > CFG["weak_relative"] * base.clamp_min(1e-12)).double(),
        ),
        1,
    )


@torch.no_grad()
def observe(net, views, loc, hidden=None):
    dev = device(net)
    count = len(loc)
    assert views.shape == (4, count, 512, 4)
    sites = torch.as_tensor(loc, device=dev, dtype=torch.long)
    q = torch.as_tensor(views.reshape(-1, 512, 4), dtype=torch.float64, device=dev)
    lens = torch.full((len(q),), 512, dtype=torch.long, device=dev)
    x, _, _, _ = relative(q, lens)
    measures = [stats(x, sites)]
    handles = []
    projected = []
    mats = matrices(net)

    def before(_, args):
        measures.append(stats(args[0], sites))

    def after(m, args, h):
        measures.append(stats(h, sites))
        if m is net.encoder[-1]:
            dh = quad(h.double().reshape(4, count, 512, 512))
            projected.append(net.joint.pack(dh.float(), mats))
            if hidden is not None:
                hidden.append((-dh).flatten(1).float())

    try:
        handles.append(net.encoder[0].register_forward_pre_hook(before))
        for mod in net.encoder:
            handles.append(mod.register_forward_hook(after))
        z = net.record(q, lens, mats)
    finally:
        for handle in handles:
            handle.remove()
    measures.append(stats(z[:, 3:], sites))
    array = state_bytes(z)
    validate(array)
    array = array.reshape(4, count, 4096)
    if not (array[:, :, :3] == array[0:1, :, :3]).all():
        raise ValueError("metadata changed")
    metrics = torch.stack(measures, 1).cpu().numpy()
    assert (
        metrics.shape == (count, len(LAYERS), len(COLS)) and np.isfinite(metrics).all()
    )
    if (metrics[:, 0, 3] != 0).any() or (metrics[:, 1, 6] != 0).any():
        raise ValueError("input contamination or spurious local interaction")
    c = array[:, :, 3:].astype("f8")
    discrepancy = np.linalg.norm(
        ((c[3] - c[2]) - (c[1] - c[0])) - projected[0].cpu().numpy(), axis=1
    )
    error = discrepancy / np.maximum(metrics[:, -1, 0], 1.0e-12)
    if not np.isfinite(error).all() or error.max() > CFG["fp32_relative"]:
        raise ValueError("write linearity failed")
    # The resolved content must clear the actual write discrepancy as well.
    metrics[:, -1, 6] *= metrics[:, -1, 3] > discrepancy
    if np.any(
        metrics[:, -1, 3]
        > metrics[:, -2, 3] + discrepancy + 1.0e-5 * np.maximum(metrics[:, -2, 0], 1.0)
    ):
        raise ValueError("linear write expands interaction")
    return array.transpose(1, 0, 2).copy(), metrics, error


def trace(net, tape, pair, ix=None, hidden=None):
    select = np.arange(len(pair.idx)) if ix is None else np.asarray(ix)
    out = []
    for s in batch(len(select), CFG["trace_batch"]):
        ids = select[s]
        out.append(observe(net, pair.inputs(tape, ids), pair.loc[ids], hidden))
    return tuple(np.concatenate(t) for t in zip(*out, strict=True))


def vectors(c):
    # Average the single edits over both backgrounds. More late, less early.
    z = c.astype("f8")
    a, b, d, e = z.transpose(1, 0, 2)
    return {
        "early": ((a - d) + (b - e)) / 2,
        "late": ((b - a) + (e - d)) / 2,
        "joint": (b - a) - (e - d),
    }


def unit(v, base):
    size = np.linalg.norm(v, axis=-1)
    valid = size > CFG["weak_relative"] * np.maximum(base, 1.0e-12)
    return v / np.maximum(size[:, None], 1.0e-30) * valid[:, None]


def directions(c):
    base = np.linalg.norm(c[:, 0].astype("f8"), axis=1)
    raw = vectors(c)
    raw["sum"] = raw["early"] + raw["late"]
    return {k: unit(v, base) for k, v in raw.items()}


def transfer(donors, product, targets):
    # No query can see its own product. Equal weights on all eligible examples.
    out = np.zeros((len(targets), donors.shape[1]), dtype="f8")
    for p in np.unique(targets):
        keep = product != p
        if not keep.any():
            raise ValueError("no independent donors")
        out[targets == p] = donors[keep].mean(0)
    return out


def reference_queries(content, pair, resolved=None):
    n = pair.count
    v = directions(content[:n])
    v["placebo"] = directions(content[n:])["joint"]
    if resolved is not None:
        v["joint"] *= resolved[:n, None]
        v["placebo"] *= resolved[n:, None]
    # Alternate signs in the frozen donor order. No retuning on candidates.
    v["dephase"] = v["joint"] * np.where(np.arange(n) % 2 == 0, 1, -1)[:, None]
    return v
