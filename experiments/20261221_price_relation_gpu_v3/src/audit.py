"""CPU exact integer reference and algebraic checks against frozen forward passes."""

import numpy as np


def near(x, n):
    d, r = np.divmod(x, n)
    return d + ((2 * r > n) | ((2 * r == n) & (d % 2 == 1)))


def dense(x, m, scale=128):
    def param(w, cap):
        return np.rint(
            w.detach().cpu().numpy().astype("f8").clip(-cap, cap) * 128
        ).astype("i8")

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
    a = x[:, :-1]

    def smooth(t, k):
        return near(1024 * t, k + abs(t))

    t = np.broadcast_to(
        smooth(np.arange(511, 0, -1)[:, None], np.array([4, 16, 64, 256])),
        (len(x), 511, 4),
    )
    loc = smooth(a, 100)
    dist = smooth(geo, 400)
    key = np.concatenate((t, loc, dist), 2)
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
    conditioned = near(rep * (256 + bias[:, :, None]), 256).clip(-384, 384)
    mem = act(
        act(conditioned.reshape(len(x), -1), net.project, 128, True),
        net.write,
        limit=256,
    )
    result = x.copy()
    digits = ((mem[:, :, None] + 256) // (2 ** np.arange(10))) % 2
    result[:, :300, 1] = 2 * x[:, :300, 1] + digits.reshape(len(x), 300)
    return result
