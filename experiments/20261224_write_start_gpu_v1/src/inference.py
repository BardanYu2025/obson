"""Inference via a materialized FP32 record. No hidden-table input to the reader."""

import torch
import numpy as np
from .identity import CFG
from .model import relative


def device(net):
    return next(net.parameters()).device


def array(x):
    return x.detach().cpu().numpy().copy()


def batch(n, size=CFG["panel_batch"]):
    for i in range(0, n, size):
        yield slice(i, min(n, i + size))


@torch.no_grad()
def matrices(net):
    key = tuple((id(p), p._version, p.device) for p in net.joint.parameters())
    if getattr(net, "_key", None) != key:
        net._frozen = net.joint.matrices()
        net._key = key
    return net._frozen


def state_bytes(z):
    a = np.ascontiguousarray(array(z), dtype="<f4")
    return np.frombuffer(a.tobytes(), dtype="<f4").reshape(-1, 4096).copy()


def validate(z):
    if (
        z.ndim != 2
        or z.shape[1] != 4096
        or z.dtype != np.float32
        or not np.isfinite(z).all()
        or not (
            (z[:, 0] >= 1)
            & (z[:, 0] <= 512)
            & (z[:, 0] == z[:, 0].astype(int))
            & (z[:, 1] > 0)
            & (z[:, 2] > 0)
        ).all()
    ):
        raise ValueError("invalid record")


@torch.no_grad()
def decode(net, z, width=None):
    validate(z)
    n = int(z[:, 0].max()) if width is None else width
    assert 512 >= n >= z[:, 0].max()
    p = array(net.recover(torch.from_numpy(z).to(device(net)), matrices(net), n))
    valid = np.arange(n)[None, :] >= n - z[:, :1]
    if not (
        np.isnan(p[~valid]).all()
        and np.isfinite(p[valid]).all()
        and (p[valid] > 0).all()
    ):
        raise FloatingPointError("invalid recovered prices")
    return p


@torch.no_grad()
def encode_batch(net, q, length=None):
    n = q.shape[1]
    assert 1 <= n <= 512 and q.shape[2] == 4
    if length is None:
        length = np.full(len(q), n)
    assert ((length >= 1) & (length <= n)).all()
    d = device(net)
    z = state_bytes(
        net.record(
            torch.as_tensor(np.ascontiguousarray(q), dtype=torch.float64, device=d),
            torch.as_tensor(length, dtype=torch.long, device=d),
            matrices(net),
        )
    )
    assert np.array_equal(z[:, 0], length)
    validate(z)
    return z


def read_batch(net, q, length=None):
    z = encode_batch(net, q, length)
    return dict(state=z, model=decode(net, z, q.shape[1]))


def panel(net, q):
    out = [read_batch(net, q[s]) for s in batch(len(q))]
    return {k: np.concatenate([v[k] for v in out]) for k in out[0]}


@torch.no_grad()
def trace_pair(net, x, y):
    # Track joint differences, never use a diagnostic tensor to decode.
    a = np.concatenate([x, y])
    d = device(net)
    length = torch.full((len(a),), x.shape[1], device=d)
    v, valid, anchor, scale = relative(torch.as_tensor(a, device=d), length)
    h = net.hidden(v, valid)
    t, b, vs = matrices(net)
    norms = []

    def diff(u):
        left, r = u.chunk(2)
        norms.append(array((left - r).flatten(1).norm(dim=1)))

    diff(v)
    diff(h)
    u = t[:, -x.shape[1] :] @ h
    for j in b:
        u = u.reshape(len(a), -1, 1024) @ j
        diff(u)
    c = net.joint.pack(h, (t, b, vs))
    diff(c)
    rec = state_bytes(
        torch.cat([length.float()[:, None], anchor[:, None], scale[:, None], c], 1)
    )
    p = decode(net, rec)
    return np.stack(norms, 1), np.split(p, 2), np.split(rec[:, 1:3], 2)
