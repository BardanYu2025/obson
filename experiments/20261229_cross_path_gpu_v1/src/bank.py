"""Only frozen records in the bank. Rebuilding cannot change the update sequence."""

import torch
from torch.nn import functional as F
from .identity import check
from .inference import device, matrices
from .questions import prompts, TRAIN, coordinates, kernel
from .writer import orth, standardize
from .model import relative
from .frozen import fingerprint
from .verify import ORDER, WORK


@torch.no_grad()
def old(parent, name, dev, folder=WORK):
    meta = ORDER["arms"][parent]["writers"][name]
    path = folder / "sealed" / parent / (name + ".pt")
    check(path, meta)
    s = torch.load(path, map_location="cpu", weights_only=True)
    assert s["identity"] == meta["identity"] and len(s["history"]) == meta["epoch"]
    for k, h in [("layer", "weights"), ("norm", "norm"), ("optimizer", "adam")]:
        assert fingerprint(s[k]) == meta[h]
    layer = s["layer"]
    assert layer["weights"].shape == (2, 4093, 4093) and layer["bias"].shape == (
        2,
        4093,
    )
    if name == "fixed":
        assert not torch.count_nonzero(layer["bias"]) and not s["optimizer"]["state"]
    return layer, params(layer, s["norm"], dev)


@torch.no_grad()
def params(layer, norm, dev):
    mu, rms = [x.to(dev) for x in norm]
    mats = [
        (orth(a.to(dev)), b.to(dev).double())
        for a, b in zip(layer["weights"], layer["bias"], strict=True)
    ]
    return mu, rms, mats


def raw(q):
    x = relative(q, torch.full((len(q),), q.size(1), device=q.device))[0]
    return F.pad(x.flatten(1), (0, 4093 - 4 * q.size(1)))


def check_changes(x, y, n):
    # Absolute quotes need not stay on the grid. Test log OHLC, all range/gap costs
    # and the two external seams before the frozen encoder touches a variant.
    def facts(p):
        return (p[..., 1] - p[..., 2]).sum(-1) + (
            p[..., 1:, 0] - p[..., :-1, 3]
        ).abs().sum(-1)

    sep = x.size(1) - n // 2
    ok = (
        torch.isfinite(y).all()
        & (y[..., 1] >= torch.maximum(y[..., 0], y[..., 3])).all()
        & (y[..., 2] <= torch.minimum(y[..., 0], y[..., 3])).all()
        & ((y[:, :, 0, 0] - x[:, None, 0, 0]).abs().max() < 1e-11)
        & ((facts(y) - facts(x)[:, None]).abs().max() < 1e-9)
    )
    for i in (sep, sep - n // 2):
        if i > 0:
            ok = ok & (
                (
                    (y[:, :, i, 0] - y[:, :, i - 1, 3])
                    - (x[:, i, 0] - x[:, i - 1, 3])[:, None]
                )
                .abs()
                .max()
                < 1e-11
            )
    if not ok:
        raise ArithmeticError("prompt geometry")


@torch.no_grad()
def encode_queries(net, x, n):
    out = []
    for a in x.split(64):
        p = prompts(a, n)
        check_changes(a, p, n)
        q = p.flatten(0, 1).exp()
        if net is None:
            v = raw(q)
        else:
            values = []
            for u in q.split(16):
                lens = torch.full(
                    (len(u),), u.size(1), device=u.device, dtype=torch.long
                )
                values.append(net.record(u, lens, matrices(net))[:, 3:].contiguous())
            v = torch.cat(values)
        if not torch.isfinite(v).all():
            raise FloatingPointError("invalid transformed content")
        out.append(v.view(len(a), 6, -1))
    return torch.cat(out)


class Bank:
    def __init__(self, log, content, variants):
        self.log = log
        self.x = content
        self.variants = variants

    @classmethod
    @torch.no_grad()
    def build(cls, net, price, records, spans=TRAIN):
        dev = device(net)
        log = torch.as_tensor(price, device=dev).double().log()
        content = torch.from_numpy(records[:, 3:].copy()).to(dev)
        v = torch.empty((len(log), len(spans), 6, content.shape[-1]), device=dev)
        for j, n in enumerate(spans):
            for start in range(0, len(log), 512):
                s = slice(start, start + 512)
                v[s, j] = encode_queries(net, log[s], n)
                if len(log) > 1000 and start % 2048 == 0:
                    print("Frozen query variants", n, start, "/", len(log), flush=True)
        return cls(log, content, v)

    @torch.no_grad()
    def sample(self, idx, direct=False, spans=TRAIN):
        # No perturbed candidate is ever supplied to the scorer.
        inputs = []
        goals = []
        for t, n in enumerate(spans):
            i, j = idx[t]
            x, y = self.log[i], self.log[j]
            if direct:
                v = encode_queries(None, x, n)
                a, b = raw(x.exp()), raw(y.exp())
            else:
                v = self.variants[i, t]
                a, b = self.x[i], self.x[j]
            inputs.append(torch.cat([a[:, None], v, b[:, None]], 1))
            goals.append(kernel(coordinates(x, n), coordinates(y, n)))
        return torch.stack(inputs), torch.stack(goals)


def moments(records, w, dev):
    x = torch.from_numpy(records[:, 3:].copy()).to(dev)
    q = torch.as_tensor(w.price, device=dev)
    other = torch.cat([raw(z) for z in q.split(256)])
    return standardize(x), standardize(other)
