"""No scoring networks. Only the two old artificial models are whitelisted."""

import json

import torch
from artificial import Axis, walk
from checks import ROOT, ensure, sha
from model import CONTENT, Model, N, relative
from torch.nn import functional as F


def load(folder, seed, name):
    path = folder / f"level-{seed}" / (name + ".pt")
    digest = json.loads((ROOT / "configs/assets.json").read_text())[str(seed)][name]
    ensure(sha(path) == digest, "unrecognized synthetic asset")
    return torch.load(path, weights_only=True, map_location="cpu")


def generate(size, seed, shock=False):
    x = walk(size, seed)
    if shock:
        g = torch.Generator().manual_seed(800000 + seed)
        gaps = torch.randint(-7, 8, (size, N), generator=g) * (
            torch.rand((size, N), generator=g) < 0.33
        )
        gaps[:, 0] = 0
        x = x + gaps.cumsum(1).unsqueeze(-1)
    return x


class Bridge:
    def __init__(self, folder, seed):
        self.net = Model()
        self.net.load_state_dict(load(folder, seed, "parent"))
        self.net.eval().requires_grad_(False)
        self.mats = self.net.joint.matrices()

    @torch.no_grad()
    def encode(self, q):
        x = q.reshape(-1, N, 4)
        parts = []
        for t in x.split(256):
            prices = 100 * torch.exp(t.double() / 1e4)
            length = torch.full((len(t),), N)
            r = self.net.record(prices, length, self.mats)
            raw = F.pad(relative(prices, length)[0].flatten(1), (0, CONTENT - N * 4))
            parts.append(torch.cat([r, raw], 1))
        return torch.cat(parts).reshape(*q.shape[:-2], 3 + 2 * CONTENT)


def split(rec):
    return rec.split((3, CONTENT, CONTENT), -1)


def restore(data):
    a = Axis()
    a.load_state_dict(data["weights"])
    return (data["avg"], data["rms"]), a.eval().requires_grad_(False).matrices()


def project(x, p):
    if p is None:
        return x
    (m, r), mat = p
    return Axis.write((x - m) / r, mat)
