"""Independent integer implementation of all writes and sliding identities."""

import numpy as np
import torch
from .grid import pack, unpack


def near(x, n):
    d, r = np.divmod(x, n)
    return d + ((2 * r > n) | ((2 * r == n) & (d % 2 == 1)))


def affine(x, m):
    def param(y, k):
        return np.rint(y.detach().double().numpy().clip(-k, k) * 128).astype("i8")

    y = x @ param(m.weight, 1.5).T + param(m.bias, 2) * 128
    assert np.max(abs(y)) < 2**24
    return near(y, 128)


def integer(net, q):
    a, b = np.split(q.astype("i8"), 2, -1)
    y = affine(a.clip(-512, 512), net.event).clip(0, 512)
    c = np.pad(y.cumsum(1), ((0, 0), (1, 0), (0, 0)))
    ix = np.arange(q.shape[1])
    t = np.concatenate(
        [near(c[:, ix] - c[:, np.maximum(ix - w, 0)], w) for w in (8, 32, 128, 512)], -1
    )
    h = affine(t, net.hist).clip(-512, 512)
    mix = np.concatenate((h, y, near(h * y, 128).clip(-512, 512)), -1)
    f = affine(affine(mix, net.fuse).clip(0, 512), net.f).clip(-256, 256)
    u = b.copy()
    u[:, :-1] += f[:, 1:]
    g = affine(affine(u.clip(-512, 512), net.wick).clip(0, 512), net.g).clip(-256, 256)
    v = a.copy()
    v[:, :-1] += g[:, 1:]
    return np.concatenate((v, u), -1)


def slide(x):
    # Transfer without the raw prices or new observation.
    q = x.roll(-1, 1)
    q[:, 0, 0] -= q[:, 0, 1]
    q[:, 0, 1] = 0
    q[:, -1] = 0
    return q


@torch.no_grad()
def verify(net, old, q):
    before = net(old)
    after, h, y = net(q, True)
    u = after.long().numpy()
    assert np.array_equal(u, integer(net, q.numpy()))
    raw = [pack(row) for row in u]
    copy = torch.tensor(np.stack([unpack(buf) for buf in raw])).float()
    assert torch.equal(copy, after) and torch.equal(net.inverse(copy), q)
    neutral = slide(net.inverse(before))
    assert torch.equal(neutral[:, :-1], q[:, :-1])
    base = net(neutral)
    add = copy - base
    assert torch.equal(add + (base - before), after - before)
    assert torch.equal(add[:, -1], q[:, -1])
    assert (add[:, :-3] == 0).all()
    aux = net.prefix(h, y, q[:, :, 2:])
    assert torch.equal(aux[:, -1], add[:, -2])
    for length in (2, 33, 145, 511):
        src = q[:, :length].clone()
        now = net(src)
        src[:, -1] = 0
        assert torch.equal(aux[:, length - 2], (now - net(src))[:, -2])
    cross = q.clone()
    cross[:, -1] = q[torch.arange(len(q)) ^ 1, -1]
    real, alt = net.scores(copy[:, :, 2:], h, y)
    assert torch.allclose(
        alt[:, -1], net.score(net(cross)[:, -2, 2:] / 128).flatten(), atol=1e-6
    )
    return np.array([len(v) for v in raw])
