"""Reusable single-state interface. No probe parameters and no per-window second record."""

import torch
from torch import nn
from .net import State, independent
from .transport import Map
from .inference import encode


class Public(nn.Module):
    def __init__(self):
        super().__init__()
        self.price = State()
        self.change = Map()

    @torch.no_grad()
    def save_window(self, ohlc):
        # Caller supplies an already validated, single-history quote window, oldest first.
        d = next(self.parameters()).device
        q = torch.as_tensor(ohlc, dtype=torch.float64, device=d)
        if (
            q.ndim != 2
            or not 1 <= len(q) <= 512
            or q.size(1) != 4
            or not torch.isfinite(q).all()
            or not (q > 0).all()
            or not (q[:, 1] >= q.amax(1)).all()
            or not (q[:, 2] <= q.amin(1)).all()
        ):
            raise ValueError("expect 1..512 valid OHLC rows")
        return encode(self, q[None])[0][0].cpu().clone()

    @torch.no_grad()
    def recover(self, z):
        bp, m, q = independent(self, z[None].to(next(self.parameters()).device))
        return q[0].cpu()


def public_weights(net):
    return {
        k: v for k, v in net.state_dict().items() if k.startswith(("price.", "change."))
    }


def reader(net, device):
    obj = Public()
    obj.load_state_dict(public_weights(net), strict=True)
    # Delete even the price encoder before decoding the replay witness.
    for name in ("lift", "row", "enc", "path", "v"):
        delattr(obj.price, name)
    return obj.to(device).eval()
