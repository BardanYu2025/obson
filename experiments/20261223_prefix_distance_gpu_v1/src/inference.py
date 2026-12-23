"""Snapshot API. No quote data needed by read()."""

import torch

from .net import Model, factors


@torch.no_grad()
def encode(net, quotes, unit):
    if quotes.ndim != 3 or quotes.size(-1) != 4 or not 1 <= quotes.size(1) <= net.n:
        raise ValueError("shape")
    if not (
        torch.isfinite(quotes).all()
        and (quotes > 0).all()
        and unit > 0
        and (quotes[..., 1] >= quotes.amax(-1)).all()
        and (quotes[..., 2] <= quotes.amin(-1)).all()
    ):
        raise ValueError("Invalid quote or price unit")
    x, _, a = factors(quotes, unit)
    return net.encoder(x, a, x.shape[1] - 1)[:, 0].contiguous()


@torch.no_grad()
def read(net, z, unit):
    # Newest first. NaNs are missing; never expose the fallback.
    if z.ndim != 2 or z.shape[-1] != net.decoder.project.in_features:
        raise ValueError("state width")
    s, ok, hard, _ = net.decoder(z)
    if not (
        torch.isfinite(s).all()
        and torch.isfinite(hard).all()
        and (z.norm(dim=1) > 0).all()
    ):
        raise ValueError("Invalid state or output")
    logp = torch.log(z.norm(dim=1).double())[:, None, None] + hard.double() * (
        unit / 10000
    )
    p = torch.exp(logp)
    if not (torch.isfinite(p).all() and (p > 0).all()):
        raise ValueError("Price out of range")
    return p.masked_fill(~ok[..., None], float("nan")), s.argmax(1) + 1


def restore(path, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    net = Model(**state["architecture"])
    net.load_state_dict(state["model"], strict=True)
    return net.to(device).eval(), state["unit"]
