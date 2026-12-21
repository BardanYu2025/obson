"""No labels below are used in encoder training. Equal amplitude, different paths."""

import numpy as np
import torch
from .data import CFG, make
from .attention import timeline
from .artificial import tape
from .audit import check


def siblings(n, seed, widths, exact=False):
    rng = np.random.default_rng(seed)
    a = np.zeros((n, 4, 512, 4), dtype="i8")
    patterns = np.array(
        [[-1, -1, 1, 1], [1, -1, -1, 1], [1, 1, -1, -1], [-1, 1, 1, -1]]
    )
    # First three = above/through/untouched, last two middle-excursion paths B,D.
    for i in range(n):
        w = int(rng.choice(widths))
        scale = 100 if exact else int(rng.integers(25, 151)) * 2
        trail = 8 if exact else int(rng.choice([8, 16, 24, 32]))
        start = 511 - trail - 4 * w
        close = np.zeros((4, 512), dtype="i8")
        # Bounded background noise with no pre-existing high or low beyond +/-scale.
        if not exact:
            close[:, 1 : start - 1] = rng.integers(
                -scale // 2, scale // 2 + 1, size=start - 2
            )
        steps = np.diff(np.rint(np.linspace(0, 2 * scale, w + 1)).astype("i8"))
        close[:, start : start + 4 * w] = (
            (patterns[:, :, None] * steps).reshape(4, -1).cumsum(1)
        )
        close[:, 511 - trail : 511 : 2] = scale
        close[:, -1] = 3 * scale // 2
        ret = np.diff(close, prepend=0)
        a[i, :, :, 0] = ret
        a[i, :, :, 2] = np.maximum(0, -ret)
        a[i, :, :, 3] = np.maximum(0, ret)
        a[i, :, -1, 2] = 3 * scale // 2
        a[i, :, -1, 3] = 2 * scale
    assert np.all(abs(a[:, :, :, 0]) == abs(a[:, :1, :, 0]))
    assert np.all(a[:, :, -9:] == a[:, :1, -9:])
    q = torch.from_numpy(a).float()
    p = timeline(q.flatten(0, 1)).reshape(n, 4, 512, 4)
    peak = p[:, :, :511, 1].amax(2)
    now = p[:, :, -1]
    role = (now[:, :, 3] <= peak).long() + (now[:, :, 1] <= peak).long()
    assert torch.equal(role, torch.tensor([0, 1, 2, 1]).expand(n, 4))
    assert torch.equal(peak[:, 1], peak[:, 3])
    assert torch.equal(p[:, 1, :511, 2].amin(1), p[:, 3, :511, 2].amin(1))
    return q


def wick(x):
    # Same closes, earlier low/high variation from just one historical wick.
    z = x[:, :1].expand(-1, 3, -1, -1).clone()
    # First historical bar closes at zero. Relocate the isolated wick to a varying lag
    # in the flat-to-bounded prefix by setting high to the required price.
    a = timeline(z.flatten(0, 1)).reshape(len(x), 3, 512, 4)
    row = torch.arange(len(x))
    idx = 1 + (row * 73) % 253
    height = (z[:, 0, -1, 0] * 2 / 3).float()
    z[row, 1, idx, 2] = 2 * height - a[row, 1, idx, 3]
    z[row, 2, idx, 2] = 4 * height - a[row, 2, idx, 3]
    return z


def mirror(q):
    return torch.stack((-q[..., 0], -q[..., 1], q[..., 3], q[..., 2]), -1)


def classify(a, b, y, v):
    x = a.astype("f8")
    t = b.astype("f8")
    mu = x.mean(0)
    scale = x.std(0).clip(0.0001)
    h = (x - mu) / scale
    g = (t - mu) / scale
    target = np.eye(y.max() + 1)[y]
    w = np.linalg.solve(
        h.T @ h + len(h) * CFG["ridge"] * np.eye(h.shape[1]), h.T @ target
    )
    logits = g @ w + target.mean(0)
    return (logits.argmax(1) == v).astype("f8")


def probe(x, n, columns):
    h = x[:, columns]
    k = h.shape[1]
    labels = np.tile(np.arange(k), len(h))
    h = h.reshape(len(h) * k, -1)
    return classify(h[: n * k], h[n * k :], labels[: n * k], labels[n * k :]).reshape(
        -1, k
    )


def fixed(x):
    p = timeline(x).float()
    # Equal 32-coordinate budget. A direct raw formula for the label is an upper bound.
    return p[:, :, [1, 3]].reshape(len(x), 16, 32, 2).mean(2).flatten(1)


@torch.no_grad()
def read(net, x, spatial):
    if net is None:
        return fixed(x).numpy()
    return torch.cat([net.read(net(batch, spatial)) for batch in x.split(48)]).numpy()


def data():
    n, m = CFG["calibration"], CFG["heldout"]
    templates = torch.cat(
        [
            siblings(n, CFG["seed_cal"], CFG["cal_len"]),
            siblings(m, CFG["seed_test"], CFG["test_len"]),
        ]
    )
    natural = torch.cat(
        [
            make(tape(i, seed + 76)[:, :512])
            for i, seed in ((n * 4, CFG["seed_cal"]), (m * 4, CFG["seed_test"]))
        ]
    )
    checkset = make(tape(24, CFG["seed_test"] + 23)[:, :513])
    return templates, natural, checkset


@torch.no_grad()
def exam(net, spatial, sets):
    x, natural, checkset = sets
    n = CFG["calibration"]
    out = {}
    for label, source in [("up", x), ("down", mirror(x))]:
        h = read(net, source.flatten(0, 1), spatial).reshape(len(x), 4, 32)
        neutral = source.clone()
        neutral[:, :, -1] = 0
        f = read(net, neutral.flatten(0, 1), spatial).reshape(len(x), 4, 32)
        out[label + "_delta"] = probe(h - f, n, [0, 1, 2]).mean(1)
        ans = probe(h, n, [0, 1, 2])
        out[label] = ans.mean(1)
        out[label + "_all"] = ans.min(1)
        for j in range(3):
            out[label + str(j)] = ans[:, j]
        out[label + "_order"] = probe(h, n, [1, 3]).mean(1)
        out[label + "_same"] = (np.ptp(h[n:, :3], axis=1) == 0).all(1).astype("f8")
    out["delta_role"] = (out["up_delta"] + out["down_delta"]) / 2
    out["role"] = (out["up"] + out["down"]) / 2
    out["order"] = (out["up_order"] + out["down_order"]) / 2
    w = read(net, wick(x).flatten(0, 1), spatial).reshape(len(x), 3, 32)
    out["isolated_wick"] = probe(w, n, [0, 1, 2]).mean(1)
    h = read(net, natural, spatial)
    p = timeline(natural).numpy()
    for field, y in [
        ("extrema_order", p[:, :, 1].argmax(1) < p[:, :, 2].argmin(1)),
        ("first_half_higher", p[:, :256, 3].mean(1) > p[:, 256:, 3].mean(1)),
        (
            "more_volatile",
            natural[:, :256, 0].abs().mean(1).numpy()
            > natural[:, 256:, 0].abs().mean(1).numpy(),
        ),
    ]:
        y = y.astype("i8")
        out[field] = (
            classify(h[: n * 4], h[n * 4 :], y[: n * 4], y[n * 4 :])
            .reshape(-1, 4)
            .mean(1)
        )
        out[field + "_frequency"] = y[n * 4 :].reshape(-1, 4).mean(1)
    if net is not None:
        a = check(net, checkset, spatial)
        out["delta_mse"] = a[:, 1]
        out["delta_zero"] = a[:, 2]
        out["bytes"] = a[:, 0]
        target = (
            torch.asinh(torch.tensor(p).float() / 800)
            .reshape(len(h), 16, 32, 4)
            .mean(2)
        )
        pred = net.path(torch.tensor(h)).reshape(-1, 16, 4)
        out["path_mse"] = (pred - target).square().mean((1, 2)).numpy()[n * 4 :]
        out["path_zero"] = target.square().mean((1, 2)).numpy()[n * 4 :]
        single = siblings(1, 0, [1], True).squeeze(0)[:3]
        vec = read(net, single, spatial)
        out["example_differences"] = np.linalg.norm(vec - np.roll(vec, 1, 0), axis=1)
    return out
