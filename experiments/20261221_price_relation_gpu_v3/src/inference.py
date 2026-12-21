"""Public input and output: a full independent window, one byte record and an external anchor."""

import numpy as np
import torch
from .data import prices, pack_grid
from .transport import encode, decode
from .audit import integer


@torch.no_grad()
def record(net, ohlc):
    raw = np.asarray(ohlc, dtype="f8")
    if raw.shape != (512, 4) or not np.isfinite(raw).all() or not (raw > 0).all():
        raise ValueError("512 valid positive bars required")
    if np.any(raw[:, 1] < np.maximum(raw[:, 0], raw[:, 3])) or np.any(
        raw[:, 2] > np.minimum(raw[:, 0], raw[:, 3])
    ):
        raise ValueError("invalid OHLC")
    p = np.rint((1e4 * np.log(raw)) * 100).astype("i8")
    q = torch.from_numpy(pack_grid(p)[None]).float()
    device = net.powers.device
    z = net(q.to(device), True).cpu().long().numpy()
    return encode(z[0]), int(p[0, 0])


@torch.no_grad()
def recover(net, blob, anchor):
    z = torch.tensor(decode(blob), device=net.powers.device).float()[None]
    q = net.recover(z, True)[0].cpu().numpy()
    return np.exp(prices(q, np.array(anchor)) / 1e6), net.read(z)[0].cpu().numpy()


@torch.no_grad()
def check(net, x):
    # Compare against a separate integer program and actual serialized state.
    z = net(x, True)
    v = z.cpu().numpy().astype("i8")
    assert np.array_equal(v, integer(net, x.cpu(), True))
    zz = torch.tensor(
        np.stack([decode(encode(row)) for row in v]), device=x.device
    ).float()
    assert torch.equal(z, zz) and torch.equal(net.recover(zz, True), x)
    return v
