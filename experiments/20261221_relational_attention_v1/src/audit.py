"""CPU exact integer reference and algebraic checks on generated windows only."""

import numpy as np
import torch
from .transport import encode, decode
from .data import drop


def near(x, n):
    d, r = np.divmod(x, n)
    return d + ((2 * r > n) | ((2 * r == n) & (d % 2 == 1)))


def dense(x, m, scale=128):
    def param(w, cap):
        return np.rint(w.detach().numpy().astype("f8").clip(-cap, cap) * 128).astype(
            "i8"
        )

    return x @ param(m.weight, 1.5).T + param(m.bias, 2) * scale


def integer(net, q, spatial):
    # Rebuild the integer coordinates, not from the feature method.
    x = q.long().numpy()
    r, g, u, d = x.transpose(2, 0, 1)
    c = r.cumsum(1)
    last = np.column_stack(
        (g[:, -1], r[:, -1] + u[:, -1], r[:, -1] - d[:, -1], r[:, -1])
    )
    geo = np.stack((c + u, c - d, c), -1)[:, :-1] - c[:, -1:, None]
    a = x[:, :-1][:, :, [0, 2, 3]]

    def smooth(t, k):
        return near(1024 * t, k + abs(t))

    t = np.broadcast_to(
        smooth(np.arange(511, 0, -1)[:, None], np.array([4, 16, 64, 256])),
        (len(x), 511, 4),
    )
    loc = smooth(a, 100)
    dist = smooth(geo, 400)
    key = np.concatenate((t, loc, dist if spatial else smooth(a, 400)), 2)
    vals = np.concatenate((t, loc, dist, smooth(geo, 80), smooth(geo, 1600)), 2)
    ask = np.concatenate((smooth(last, 100), smooth(last, 800)), 1)

    def act(x, m, scale=128, relu=False, limit=384):
        return near(dense(x, m, scale), scale).clip(0 if relu else -limit, limit)

    k = act(act(key, net.key, 1024, True), net.logits)
    bias = act(ask, net.query, 1024)
    w = near((k + bias[:, None, :] + 192).clip(0, 496) ** 2, 1024) + 1
    v = near(dense(vals, net.value, 1024), 2048).clip(-127, 127)
    total = w.transpose(0, 2, 1) @ v
    rep = near(2 * total, w.sum(1)[:, :, None])
    z = np.concatenate((rep.reshape(len(x), -1), near(ask, 8)), 1)
    mem = act(act(z, net.project, 128, True), net.write, limit=256)
    result = x.copy()
    result[:, :-1, 1] += near(12 * (mem @ net.P.numpy().astype("i8").T), 128).clip(
        -256, 256
    )
    return result


@torch.no_grad()
def check(net, old, spatial):
    q = drop(old[:, :512])
    q[:, -1] = old[:, -1]
    before = net(old[:, :512], spatial)
    base = net(drop(net.recover(before, spatial)), spatial)
    z = net(q, spatial)
    assert np.array_equal(z.numpy(), integer(net, q, spatial))
    raw = [encode(a) for a in z.long().numpy()]
    copy = torch.tensor(np.stack([decode(v) for v in raw])).float()
    assert torch.equal(copy, z)
    assert torch.equal(net.recover(copy, spatial), q)
    d = copy - base
    assert torch.equal(copy - before, d + (base - before))
    assert torch.equal(d[:, -1], q[:, -1])
    assert torch.equal(copy[:, :-1, 0], q[:, :-1, 0])
    assert torch.allclose(net.read(d), net.read(copy) - net.read(base), atol=1e-5)
    # Independently build new reference from the completed window (no anchor).
    neutral = q.clone()
    neutral[:, -1] = 0
    assert torch.equal(net(neutral, spatial), base)
    pred = net.delta(net.read(d))
    y = torch.asinh(q[:, -1] / 150)
    return np.column_stack(
        ([len(v) for v in raw], (pred - y).square().mean(1), y.square().mean(1))
    )
