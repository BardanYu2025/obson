"""CPU-only artificial price stream. No observation or weight from any real market."""

import json
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import pad
from checks import ROOT, sha
from model import Model
from order import fields, unit

TRAIN = (64, 128, 512)
TEST = (96, 192, 384)
D, K = 4093, 96
BATCH = 32


def stream(size, key, kind):
    r = np.random.default_rng(key)

    def noise(lo, hi):
        return r.integers(lo, hi + 1, (size, 512))

    # Persistent and alternating drifts, volatility regimes, opening discontinuities.
    amp = r.integers(1, 4, (size, 16)).repeat(32, 1)
    slow = r.integers(-1, 2, (size, 16)).repeat(32, 1)
    fast = r.integers(-1, 2, (size, 64)).repeat(8, 1)
    body = (noise(-2, 2) + fast + slow) * amp
    gap = noise(-2, 2) * (noise(0, 7) == 0)
    up, down = noise(0, 4) * amp, noise(0, 4) * amp
    if kind == "shock":
        gap += noise(-8, 8) * (noise(0, 3) == 0)
        up += noise(4, 24) * (noise(0, 9) == 0)
        down += noise(4, 24) * (noise(0, 9) == 0)
    else:
        assert kind == "walk"
    gap[:, 0] = 0
    c = (body + gap).cumsum(1)
    o = c - body
    return torch.from_numpy(
        np.stack([o, np.maximum(o, c) + up, np.minimum(o, c) - down, c], 2)
    ).float()


def change(x, order):
    rev = x.flip(1)
    if order:
        return x[:, :1, :1] + rev[:, :, [3, 1, 2, 0]] - x[:, -1:, 3:]
    return x[:, :1, :1] + x[:, -1:, 3:] - rev[:, :, [3, 2, 1, 0]]


def views(x, n, order):
    a, b = x[:, -n : -n // 2], x[:, -n // 2 :]
    s, t = change(a, order), change(b, order)
    diff = s[:, -1:, 3:] - a[:, -1:, 3:]
    return torch.stack(
        [
            torch.cat([x[:, :-n], u, v], 1)
            for u, v in [(a, b), (a, t), (s, b + diff), (s, t + diff)]
        ],
        1,
    )


def targets(q, n):
    v = q.numpy().astype(float)
    y = fields(v, n)[0]
    m = v[:, -n:].reshape(len(v), 2, n // 2, 4).mean(-1)
    z = unit(m + m[..., ::-1] - 2 * m.mean(-1, keepdims=True))
    return [torch.from_numpy(a) for a in (z, y["old"], y["nested"])], torch.from_numpy(
        np.sign(y["ramp"])
    )


def parent(seed, path):
    assert seed in (1811, 1812)
    f = Path(path) / f"level-{seed}" / "parent.pt"
    assert (
        sha(f)
        == json.loads((ROOT / "configs/assets.json").read_text())[str(seed)]["parent"]
    )
    net = Model().eval().requires_grad_(False)
    net.load_state_dict(torch.load(f, weights_only=True, map_location="cpu"))
    return net, net.joint.matrices()


def scale(x):
    return (
        ((x[:, :, 1] - x[:, :, 2]).sum(1) + (x[:, 1:, 0] - x[:, :-1, 3]).abs().sum(1))
        / x.shape[1]
    ).clamp_min(1.0e-8)


@torch.no_grad()
def encode_blocks(net, x):
    m, mats = net
    q = (x - x[:, :1, :1]).double().div(1e4).exp() * 100
    assert x.shape[1:] == (32, 4)
    return torch.cat(
        [m.record(a, torch.full((len(a),), 32), mats)[:, 2:] for a in q.split(384)]
    )


@torch.no_grad()
def bank(net, x):
    # Only three chunk orientations are required for spans divisible by 64.
    a = x.reshape(-1, 32, 4)
    return torch.stack(
        [encode_blocks(net, t) for t in (a, change(a, False), change(a, True))], 1
    ).view(len(x), x.shape[1] // 32, 3, 254)


def packet(x, b, raw=False):
    w = x.shape[1]
    assert w % 32 == 0 and w <= 512
    origin = x[:, :1, :1]
    s = scale(x)
    if raw:
        features = (x - origin) / s[:, None, None]
        content = pad(features.flatten(1), (2048 - 4 * w, D - 2048))
    else:
        # 16 x (1 opening, 1 amplitude, 253 learned content). Global coordinates
        # replace local absolute levels. No semantic labels or time-of-event fields.
        start = (x[:, ::32, 0] - origin[:, 0]) / s[:, None]
        h = torch.cat([start[:, :, None], b[:, -w // 32 :]], -1)
        content = pad(h.flatten(1), (255 * (16 - w // 32), D - 4080))
    return torch.cat([s.new_full((len(s), 1), w), origin[:, 0], s[:, None], content], 1)


def read(net, record):
    model, mats = net
    assert (record[:, 0] == 512).all()
    t = record[:, 3 : 3 + 4080].reshape(-1, 255)
    v = torch.cat(
        [t.new_full((len(t), 1), 32), t.new_full((len(t), 1), 100), t[:, 1:]], -1
    )
    h = torch.cat([model.recover(a, mats) for a in v.split(384)])
    local = 1e4 * torch.log(h / 100)
    base = record[:, 1:2] + record[:, 2:3] * t[:, 0].reshape(-1, 16)
    return (local + base.reshape(-1, 1, 1)).reshape(-1, 512, 4)


def query(net, x, b, n, crop, raw, order):
    v = views(x, n, order)
    if crop:
        v = v[:, :, -n:]
    blocks = None
    if not raw:
        if n % 64:
            u = v.reshape(-1, 32, 4)
            blocks = encode_blocks(net, u).view(len(x) * 4, -1, 254)
        else:
            a = b[:, :, 0]
            w = n // 64
            rev = b[:, :, 1 + int(order)]
            i, j = a[:, -2 * w : -w], a[:, -w:]
            s, t = rev[:, -2 * w : -w].flip(1), rev[:, -w:].flip(1)
            blocks = torch.stack(
                [
                    torch.cat([a[:, : -2 * w], p, q], 1)
                    for p, q in ((i, j), (i, t), (s, j), (s, t))
                ],
                1,
            ).flatten(0, 1)
    return packet(v.flatten(0, 1), blocks, raw)[:, 3:].reshape(len(x), 4, D)
