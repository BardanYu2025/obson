"""Evaluate saved synthetic states only after training. No score feeds scheduling."""

import numpy as np
import torch
from .attention import timeline
from .train import same_new_bar, change_target, opposite
from .measure import apply, fit
from .data import clear
from .market import batches


def labels(x):
    p = timeline(x).numpy()
    o, h, low, c = p.transpose(2, 0, 1)

    def side(h, c):
        level = h[:, -33:-1].max(1)
        return (c[:, -1] <= level).astype("i4") + (h[:, -1] <= level)

    return np.stack(
        [
            side(h, c),
            side(-low, -c),
            np.sign(c[:, -1] - o[:, 0]),
            np.sign(low.argmin(1) - h.argmax(1)),
        ],
        1,
    )


def annotate(y):
    return [*y.T[:2], *(np.where(a == 0, -1, a > 0) for a in y.T[2:])]


@torch.no_grad()
def assess(net, scene):
    xs = torch.cat([v[0] for v in batches(scene, "fit")])
    a = net.read(net(xs, True)).numpy()
    params = [fit(a, y, k) for y, k in zip(annotate(labels(xs)), (3, 3, 2, 2))]
    n = 2 if scene == "noise" else 1
    data = list(batches(scene, "test"))
    x = torch.cat([u[0] for u in data])
    seen = torch.cat([u[3] for u in data])
    pairs = len(x) // (2 * n)

    def pool(v):
        # Preserve the independent parent even with both signs present.
        return v.reshape(-1, n, 16, 2).mean((1, 3)).reshape(pairs)

    rows = []
    for i in range(0, len(x), 256):
        a = x[i : i + 256]
        s = seen[i : i + 256]
        z = net(a, True)
        assert torch.equal(net.recover(z, True), a)
        blank = a.clone()
        blank[:, -1] = 0
        alt = a.clone()
        alt[:, -1] = opposite(a[:, -1])
        r = net.read(z)
        via = net.read(net(torch.cat([blank, alt, clear(a, s)]), True))
        zero, cross, masked = via.chunk(3)
        endpoint = net.delta(r - zero)
        change = net.change(same_new_bar(r, zero, cross))
        path = net.path(r)
        goal = (
            torch.asinh(timeline(a).float() / 800)
            .reshape(len(a), 16, 32, 4)
            .mean(2)
            .flatten(1)
        )
        cols = []
        for y, t in [
            (endpoint, torch.asinh(a[:, -1] / 150)),
            (change, change_target(a)),
            (path, goal),
        ]:
            cols.extend([(y - t).square().mean(1), t.square().mean(1)])
        h = ~s
        body = (a[:, :, 0] * h).sum(1) - a[torch.arange(len(a)), h.long().argmax(1), 1]
        truth = torch.asinh(body / h.sum(1).sqrt() / 100)
        pred = net.blank(masked)[:, 0]
        if n == 2:
            first, second = pred.reshape(-1, n, 32).unbind(1)
            assert torch.equal(first, second)
            left, right = truth.reshape(-1, n, 32).unbind(1)
            assert torch.equal(left, -right)
        cols.extend([(pred - truth).square(), truth.square()])
        rows.append((r.numpy(), torch.stack(cols, 1).numpy()))
    raw = np.concatenate([v for _, v in rows])
    y = annotate(labels(x))
    z = np.concatenate([v for v, _ in rows])
    cols = [pool(v) for v in raw.T]
    for v, c, k in zip(y, params, (3, 3, 2, 2)):
        hit = apply(z, c).argmax(-1) == v
        for j in range(k):
            cols.extend([pool(hit & (v == j)), pool(v == j)])
    return np.array(cols).T


def summarize(a):
    # Input is a row of parent-summed numerator/denominator pairs, last axis.
    num, den = a[..., 0::2], a[..., 1::2]
    if (den <= 0).any():
        raise ValueError("missing support")
    r = num / den
    return np.stack(
        [
            r[..., 0],
            r[..., 1],
            0.5 * (r[..., 0] + r[..., 1]),
            r[..., 2],
            r[..., 3],
            r[..., 4:10].mean(-1),
            r[..., 10:12].mean(-1),
            r[..., 12:14].mean(-1),
        ],
        -1,
    )


FIELDS = [
    "endpoint_error",
    "background_error",
    "delta_error",
    "path_error",
    "mask_net_error",
    "role",
    "direction",
    "order",
]
