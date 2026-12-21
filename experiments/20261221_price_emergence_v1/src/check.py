import numpy as np
import torch
from .lattice import pack, unpack


def nearest(x, n):
    k, r = np.divmod(x, n)
    return k + ((2 * r > n) | ((2 * r == n) & ((k & 1) == 1)))


def dense(x, layer, clip):
    def coef(p):
        return np.rint(p.detach().numpy().astype(float).clip(-clip, clip) * 256).astype(
            np.int64
        )

    v = (
        x @ coef(layer.weight).T
        + np.rint(layer.bias.detach().numpy().astype(float).clip(-2, 2) * 256).astype(
            np.int64
        )
        * 128
    )
    assert np.max(np.abs(v)) < 2**24
    return nearest(v, 256)


def shift(x, layer):
    h = dense(x, layer.embed, 1.5).clip(0, 512)
    blocks = [h]
    for w in (8, 32, 128):
        a = np.pad(h, ((0, 0), (w, w), (0, 0)))
        prefix = np.pad(a.cumsum(1), ((0, 0), (1, 0), (0, 0)))
        t = nearest(prefix[:, w:] - prefix[:, :-w], w)
        blocks.extend([t[:, :512], t[:, w + 1 : w + 513]])
    t = dense(np.concatenate(blocks, -1), layer.fuse, 1.5).clip(0, 512)
    return dense(t, layer.write, 1.5).clip(-512, 512)


def mod(x):
    return (x + 2048) % 4096 - 2048


def reference(x, net):
    a, b = np.split(x.astype(np.int64), 2, axis=-1)
    u = mod(b + shift(a, net.f))
    v = mod(a + shift(u, net.g))
    return np.concatenate([v, u], -1)


@torch.no_grad()
def apply(net, q, check=False):
    inp = torch.from_numpy(q.astype(np.float32))
    flat = net(inp)
    assert (
        torch.equal(flat, flat.round()) and flat.min() >= -2048 and flat.max() <= 2047
    )
    c = flat.reshape(-1, 512, 4).numpy().astype(np.int16)
    u = unpack(pack(c))
    assert np.array_equal(u, c)
    inv = torch.cat(
        [net.recover(v) for v in torch.from_numpy(u).float().flatten(1).split(7)]
    )
    assert torch.equal(inv, inp)
    if check:
        assert np.array_equal(c, reference(q, net))
    return u.astype(float)


def strength(p):
    # Block-local first step never uses a close from a different support.
    q = p.reshape(-1, 64, 8, 4)
    r = np.diff(q[:, :, :, 3], axis=2, prepend=q[:, :, :1, 0])
    return np.sqrt(np.mean(r * r, axis=2))


def margin(x, center=False):
    a = x.reshape(len(x), -1).astype(float)
    if center:
        a = a - a.mean(1, keepdims=True)
    a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    return np.sum(a[::3] * (a[1::3] - a[2::3]), 1)
