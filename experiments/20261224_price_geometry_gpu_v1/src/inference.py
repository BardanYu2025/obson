"""Batched encoding and replay with a 4096-coordinate FP32 record."""

import numpy as np
import torch
from .identity import CFG
from .net import relative, independent
from .train import targets, ARMS


def batch(n, b=None):
    size = b or CFG["panel_batch"]
    for j in range(0, n, size):
        yield slice(j, j + size)


def device(net):
    return next(net.parameters()).device


def array(x):
    return x.detach().cpu().numpy()


def bytes32(a):
    assert a.dtype == np.float32
    return np.frombuffer(a.tobytes(), dtype="<f4").reshape(a.shape).copy()


def encode(net, q, lengths=None, trace=None):
    n = (
        torch.full((len(q),), q.shape[1], device=q.device, dtype=torch.long)
        if lengths is None
        else lengths
    )
    x, mask, anchor = relative(q, n)
    m = net.price.encode(x, mask, trace)
    z = torch.cat([n[:, None].float(), anchor[:, None].float(), net.change(m)], 1)
    return z, m, x, mask


class Precision:
    def __init__(self):
        self.n = 0
        self.error = 0.0
        self.drift = 0.0

    def record(self, m, a, bp, p):
        err = (a.double() - m).norm(dim=1) / m.double().norm(dim=1).clamp_min(1e-30)
        self.n += len(m)
        val = array(torch.stack([err.max(), (bp - p).abs().max().double()]))
        if not np.isfinite(val).all():
            raise FloatingPointError("roundtrip")
        self.error = max(self.error, float(val[0]))
        self.drift = max(self.drift, float(val[1]))

    def result(self):
        return dict(
            n=self.n,
            worst_relative=self.error,
            max_drift_bp=self.drift,
            passed=self.n > 0
            and self.error < CFG["fp32_relative"]
            and self.drift < CFG["drift_bp"],
        )


@torch.no_grad()
def read_batch(net, q, precision, lengths=None, features=False, trace=False):
    t = [] if trace else None
    d = device(net)
    raw = torch.as_tensor(q, device=d, dtype=torch.float64)
    lens = None if lengths is None else torch.as_tensor(lengths, device=d)
    z, m, x, mask = encode(net, raw, lens, t)
    saved = bytes32(array(z))
    restored = torch.as_tensor(saved, device=d)
    bp, a, p = independent(net, restored, q.shape[1])
    base = net.price.decode(m, mask)
    precision.record(m, a, base, bp)
    orig = restored[:, 1, None, None].double() * torch.exp(base.double() / 1e4)
    if not torch.isfinite(p).all() or not (p > 0).all():
        raise FloatingPointError("price")
    out = dict(state=saved, model=array(p), base=array(orig))
    if features:
        out.update(
            direct=array(m),
            fixed=array(net.fixed(m)),
            learned=saved[:, 2:],
            linearized=array(net.linearized(m)),
        )
    if trace:
        for j, h in enumerate(t):
            out[f"layer{j}"] = array(h)
    return out


def combine(parts):
    return {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}


def panel(net, q, precision, features=False):
    return combine(
        [read_batch(net, q[j], precision, features=features) for j in batch(len(q))]
    )


@torch.no_grad()
def initial(net, q, need_prices):
    def one(x):
        x, mask, a = relative(
            torch.as_tensor(x, device=device(net)),
            torch.full((len(x),), x.shape[1], device=device(net), dtype=torch.long),
        )
        m = net.price.encode(x, mask)
        if need_prices:
            return array(
                a[:, None, None].float().double()
                * torch.exp(net.price.decode(m, mask).double() / 1e4)
            )
        return array(m)

    return np.concatenate([one(q[j]) for j in batch(len(q))])


@torch.no_grad()
def relation_metrics(net, q, features, scale):
    t = torch.as_tensor(q, device=device(net))
    lens = torch.full((len(t),), t.shape[1], device=t.device, dtype=torch.long)
    y, mask = targets(relative(t, lens)[0], lens)
    out = {}
    for a in ARMS:
        pred = net.head[a](torch.as_tensor(features[a], device=t.device))
        err = (pred - y) / torch.as_tensor(scale, device=t.device)[
            net.scale_index, net.side_index
        ]
        use = mask & (y != 0)
        norms = torch.stack(
            [
                err[mask].square().mean(),
                err[use].square().mean(),
                err[mask & ~use].square().mean(),
                (pred[use] * y[use] > 0).float().mean(),
            ]
        )
        out[a] = [float(v) if np.isfinite(v) else None for v in array(norms)]
    out["coordinate_displacement"] = float(
        np.linalg.norm(features["learned"] - features["direct"])
        / max(1e-20, np.linalg.norm(features["direct"]))
    )
    return out


@torch.no_grad()
def diagnostic_batch(net, q, features, scale):
    # Sufficient statistics, not means of means from differently sized batches.
    x = torch.as_tensor(q, device=device(net))
    lengths = torch.full((len(x),), 512, device=x.device, dtype=torch.long)
    y, _ = targets(relative(x, lengths)[0], lengths)
    unit = torch.as_tensor(scale, device=x.device)[net.scale_index, net.side_index]
    outputs = []
    for name in ARMS:
        p = net.head[name](torch.as_tensor(features[name], device=x.device))
        e = ((p - y) / unit) ** 2
        nz = y != 0
        outputs.append(
            torch.stack(
                [
                    torch.ones_like(e),
                    nz.double(),
                    (p * y > 0).double(),
                    e,
                    e * nz,
                    e * (~nz),
                    (y / unit) ** 2,
                ],
                -1,
            ).sum(0)
        )
    return array(torch.stack(outputs))


def diagnostics(values):
    out = {}
    for arm, total in zip(ARMS, values, strict=True):
        out[arm] = {}
        i = 0
        for s in CFG["spans"]:
            n = 1024 // s
            for h, name in enumerate(["high", "low"]):
                a, b, c, d, e, f, g = total[i + h : i + n : 2].sum(0)
                out[arm][f"{s}-{name}"] = dict(
                    count=int(a),
                    nonzero=int(b),
                    mse=float(d / a),
                    always_zero_mse=float(g / a),
                    nonzero_mse=float(e / b) if b else None,
                    zero_mse=float(f / (a - b)) if a > b else None,
                    sign_on_nonzero=float(c / b) if b else None,
                )
            i += n
    return out
