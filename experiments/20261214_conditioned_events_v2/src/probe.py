"""Single shared predicate trained only on individual synthetic paths."""

import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .data import generate, window


def panel(kind, seed, n):
    # Earlier candidates at slots 0..7. Slot 8 is a separate, later query.
    g = np.random.default_rng([seed, 13])
    if kind == "bag":
        a = g.standard_normal((n, 2, 511))
        a = (a / np.sqrt((a * a).mean(-1, keepdims=True))).astype("float32")
        candidates = g.permuted(np.repeat(a[:, 0:1], 8, axis=1), axis=2)
        if not np.all(np.sort(candidates, axis=2) == np.sort(a[:, :1], axis=2)):
            raise ValueError("inconsistent bag")
        x = np.concatenate([candidates, a[:, 1:]], axis=1)
    elif kind == "held":
        x = (
            window(generate(seed, 0, n * 9, kind, length=512))
            .numpy()
            .reshape(n, 9, 511)
        )
    else:
        raise ValueError(kind)
    start = np.arange(9 * n).reshape(n, 9) * 1512 + g.integers(504, size=(n, 9))
    if np.diff(start.ravel()).min() <= 512:
        raise ValueError("overlap")
    return dict(x=x, start=start)


def bridge(x):
    # Relative to the chord through BOTH endpoints of a completed window.
    return (x - x.mean(1, keepdim=True)).cumsum(1)


def margin(x, side, height):
    return side * bridge(x) - height * math.sqrt(511)


def parsed(codec, z):
    if not codec.net.split:
        raise ValueError("requires the protected group sum")
    fields, pos, small = codec.local(z)
    mean = fields[:, :, 0].repeat_interleave(8, 1) / math.sqrt(8.0)
    return fields, pos, small.scatter(1, pos, mean)


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(
            nn.Linear(14, 48), nn.SiLU(), nn.Linear(48, 48), nn.SiLU(), nn.Linear(48, 8)
        )
        nn.init.zeros_(self.local[-1].weight)
        nn.init.zeros_(self.local[-1].bias)

    def forward(self, parts, side, height):
        fields, pos, coarse = parts
        m = margin(coarse, side, height)
        center = m.gather(1, pos).reshape(-1, 63, 8)
        # Sign-normalize coefficients, never availability bits.
        signed = fields[:, :, :4] * side.unsqueeze(-1)
        features = torch.cat([signed, fields[:, :, 4:], center.clamp(-5, 5)], dim=-1)
        corrected = center + self.local(features)
        return m.scatter(1, pos, corrected.flatten(1))[:, :510]


def fit(codec, config):
    torch.manual_seed(config["init"])
    model = Reader()
    opt = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=0.0)
    n = config["batch"]
    rng = np.random.default_rng([config["seed"], 57])
    trace = []
    for step in range(config["updates"]):
        x = window(generate(config["seed"], step, n, "mix", length=512))
        phase = torch.from_numpy(rng.integers(504, size=n))
        side = torch.from_numpy(rng.choice([-1.0, 1.0], size=(n, 1))).float()
        height = torch.from_numpy(
            rng.uniform(*config["threshold"], size=(n, 1))
        ).float()
        with torch.no_grad():
            features = parsed(codec, codec.encode(x, phase))
            label = (margin(x, side, height)[:, :510] > 0).float()
        opt.zero_grad(set_to_none=True)
        scores = model(features, side, height)
        loss = F.binary_cross_entropy_with_logits(scores, label)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), config["clip"], error_if_nonfinite=True
        )
        opt.step()
        trace.append(loss.item())
    return model.eval().requires_grad_(False), opt.state_dict(), trace
