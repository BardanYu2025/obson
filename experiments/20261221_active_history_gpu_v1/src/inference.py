"""Public input and output: a full independent window, one byte record and an external anchor."""

import numpy as np
import torch

from .audit import integer
from .data import pack_grid, prices
from .transport import decode, encode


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


@torch.no_grad()
def recall(study, blob, side=1, task="path", hole=None):
    """Research query on the single saved record. No raw cache or oracle index."""
    from .history import scene, local
    from .learner import choose, questions

    if side not in (-1, 1) or task not in ("path", "shape"):
        raise ValueError("query")
    net = study.models[0]
    record_tensor = torch.as_tensor(decode(blob), device=study.device).float()[None]
    x = net.recover(record_tensor, True)
    valid = torch.ones_like(x[:, :, 0], dtype=torch.bool)
    if hole is not None:
        left, width = hole
        if (
            width not in (4, 8, 16, 32)
            or left % width
            or not width <= left <= 512 - 2 * width
        ):
            raise ValueError("interior hole")
        valid[:, left : left + width] = False
    state = scene(study.models, x, valid, side)
    if hole is None and not torch.equal(net.read(record_tensor), state.g):
        raise ValueError("wrong frozen seed or invalid record")
    k = int(task == "shape")
    choice = choose(study.policy["active"], state.g, state)
    evidence = local(state, choice[:, k])
    result = dict(
        address=int(choice[0, k]), background=state.g[0].cpu(), local=evidence[0].cpu()
    )
    if hole is not None:
        bank = evidence[:, None, None, :].expand(-1, 2, -1, -1)
        result["estimate"] = study.reader(state.g, questions(state), bank)[
            0, k, 0
        ].cpu()
    return result
