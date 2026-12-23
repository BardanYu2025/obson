"""Artificial numbers only. Not imported by the raw arithmetic path."""

import io
import math
import numpy as np
import torch
from torch import nn
from .identity import CFG
from .shape import State
from .transport import Map


def inspect_shapes():
    torch.set_num_threads(1)
    torch.manual_seed(CFG["shape_seed"])
    assert torch.__version__.split("+")[0] == "2.8.0" and np.__version__ == "2.3.3"
    model = State()
    transform = Map()
    head = nn.Linear(CFG["content"], 2 * sum(512 // s for s in CFG["spans"]))

    def count(m):
        return sum(p.numel() for p in m.parameters())

    parts = dict(
        trunk=count(model),
        map=count(transform),
        temporary_head=count(head),
        position=model.p.numel(),
        value_in=count(model.v),
        value_out=count(model.u),
    )
    results = []
    for n in CFG["shape_lengths"]:
        model.zero_grad(set_to_none=True)
        transform.zero_grad(set_to_none=True)
        head.zero_grad(set_to_none=True)
        # Artificial OHLC in log bp around a fixed anchor. Never market samples.
        c = torch.randn(1, n).cumsum(1)
        o = torch.nn.functional.pad(c[:, :-1], (1, 0))
        x = torch.stack(
            [
                o,
                torch.maximum(o, c) + torch.rand_like(c),
                torch.minimum(o, c) - torch.rand_like(c),
                c,
            ],
            2,
        )
        z = model.encode(x)
        m = z[:, 2:]
        mapped = transform(m.detach())
        archive = io.BytesIO()
        torch.save(torch.cat([z[:, :2].detach(), mapped.detach()], 1), archive)
        archive.seek(0)
        saved = torch.load(archive, weights_only=True)
        assert saved.shape == (1, 4096) and saved.dtype == torch.float32
        with torch.no_grad():
            restored = transform.inverse(saved[:, 2:])
            rel = float((restored - m).norm() / m.norm())
            decoded = model.decode(torch.cat([saved[:, :2], restored], 1))
        y = model.decode(z)
        assert (
            y.shape == (1, n, 4)
            and torch.isfinite(y).all()
            and torch.isfinite(decoded).all()
        )
        drift = float((y.detach() - decoded).abs().max())
        keep = torch.ones_like(x, dtype=torch.bool)
        keep[:, 0, 0] = False
        price = (y - x)[keep].abs().mean()
        params = list(model.parameters())
        expected = torch.autograd.grad(price, params, retain_graph=True)
        # Dummy nonzero loss tests gradient routing alone. No real supervision.
        dummy = head(mapped).square().mean()
        (price + dummy).backward()
        assert all(
            torch.isfinite(g).all() and torch.equal(g, p.grad)
            for g, p in zip(expected, params, strict=True)
        )
        assert all(
            torch.isfinite(p.grad).all() and p.grad.norm() > 0
            for p in transform.parameters()
        )
        results.append(
            dict(
                n=n,
                content_error=rel,
                decode_drift_bp=drift,
                price_gradient_identical=True,
            )
        )
    stress = []
    with torch.no_grad():
        for q in [-4, 0, 4]:
            x = torch.randn(24, 4094) * (10.0**q)
            y = transform(x)
            err = ((transform.inverse(y) - x).norm(dim=1) / x.norm(dim=1)).max()
            stress.append(dict(power=q, worst_relative=float(err)))
        # Linear factor only. Restrict hidden variation to the four columns of the lift.
        a = model.p.double().numpy()
        b = (model.v.weight.double() @ model.lift.weight.double()).numpy()
        w = (a[:, :, None] * b[None]).transpose(1, 0, 2).reshape(4094, -1) / math.sqrt(
            512
        )
        # First open is anchored. Reverse age order puts it in the oldest block.
        w = np.delete(w, 2044, axis=1)
        ev = np.linalg.eigvalsh(w.T @ w)
        sig = np.sqrt(np.maximum(ev, 0))
        direct = dict(
            rows=len(w),
            cols=w.shape[1],
            min=float(sig[0]),
            max=float(sig[-1]),
            rank=int((sig > sig[-1] * 1e-7).sum()),
        )
    return dict(
        parameters=parts, lengths=results, roundtrip=stress, linear_component=direct
    )
