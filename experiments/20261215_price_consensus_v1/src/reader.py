"""Multiscale displacement votes, followed by a pinned within-block residual."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .identity import CFG

# Breadth-first tree: rows 0..30 span integral numbers of 32-bar blocks.
# The separate suffix of length 16 has no independent block endpoints.
RANGES = tuple((i, i + k) for k in (16, 8, 4, 2, 1) for i in range(0, 16, k))
SUFFIX = (31, 14, 2, 0)
STORED = tuple(k for k in range(32) if k not in SUFFIX) + SUFFIX
TREE = [STORED.index(k) for k in range(32)]


def system(locked):
    # delta[0] is always zero; constrained delta[8] and delta[16] are eliminated, not penalized.
    eye = torch.eye(17, dtype=torch.float64)[:, 1:]
    a = torch.stack([eye[j] - eye[i] for i, j in RANGES])
    w = torch.tensor([1 / (j - i) for i, j in RANGES], dtype=torch.float64)
    choose = [j for j in range(16) if not locked or j not in (7, 15)]
    basis = torch.eye(16, dtype=torch.float64)[:, choose]
    design = a @ basis
    rhs = design.T * w
    pinv = basis @ torch.linalg.solve(rhs @ design, rhs)
    return a.float(), pinv.float()


def candle_features(y):
    o, h, low, c = y.unbind(-1)
    delta = torch.diff(c, dim=1, prepend=torch.zeros_like(c[:, :1]))
    fields = torch.stack(
        (delta, c - o, h - torch.maximum(o, c), torch.minimum(o, c) - low), -1
    )
    return delta, torch.asinh(fields / 4)


def price_patches(features):
    # The 16 shortest patches are one-to-one with the full original quote in log coordinates.
    patch = []
    for width in (512, 256, 128, 64, 32):
        parts = features.reshape(len(features), -1, 32, width // 32, 4)
        patch.append(parts.mean(3).flatten(2))
    return torch.cat(patch, 1)


def rebuild(y, ends, shrink):
    # Use previous close's correction to translate each open. Preserve the predicted gaps
    # and wick lengths exactly. No true anchor other than the window origin.
    o, h, low, c = y.unbind(-1)
    q = shrink.reshape(-1, 16, 32)
    bridge = (q - q.mean(-1, keepdim=True)).cumsum(-1)
    prev = F.pad(ends[:, :-1], (1, 0))
    t = torch.arange(1, 32, device=y.device, dtype=y.dtype) / 32
    inside = prev[:, :, None] * (1 - t) + ends[:, :, None] * t + bridge[:, :, :-1]
    correction = torch.cat([inside, ends[:, :, None]], -1).flatten(1)
    op = o + F.pad(correction[:, :-1], (1, 0))
    cl = c + correction
    up = (h - torch.maximum(o, c)).clamp_min(0)
    down = (torch.minimum(o, c) - low).clamp_min(0)
    return torch.stack(
        [op, torch.maximum(op, cl) + up, torch.minimum(op, cl) - down, cl], -1
    )


class Consensus(nn.Module):
    """Every learned number comes from the stored state or its original reconstruction."""

    def __init__(self, arm):
        super().__init__()
        if arm not in CFG["arms"]:
            raise ValueError(arm)
        self.arm = arm
        a, inv = system(arm == "locked")
        self.register_buffer("a", a)
        self.register_buffer("inv", inv)
        self.register_buffer("length", torch.tensor([j - i for i, j in RANGES]).float())
        self.register_buffer(
            "bounds", torch.tensor([[i / 16, j / 16] for i, j in RANGES])
        )
        # Input: local differences at 32 addresses per interval, retaining all bars in the 16 leaves.
        self.project = nn.Sequential(
            nn.Linear(256 + 32 * 4 + 5, 192), nn.LayerNorm(192), nn.SiLU()
        )
        self.context = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    192,
                    4,
                    384,
                    dropout=0.0,
                    batch_first=True,
                    norm_first=True,
                    activation="gelu",
                )
                for _ in range(2)
            ]
        )
        self.vote = nn.Sequential(nn.LayerNorm(192), nn.Linear(192, 1))
        self.denoise = nn.Sequential(
            nn.Conv1d(4, 32, 5, padding=2),
            nn.SiLU(),
            nn.Conv1d(32, 32, 3, padding=1),
            nn.SiLU(),
            nn.Conv1d(32, 1, 1),
        )
        nn.init.zeros_(self.vote[-1].weight)
        nn.init.zeros_(self.vote[-1].bias)
        nn.init.zeros_(self.denoise[-1].weight)
        nn.init.constant_(self.denoise[-1].bias, -4.0)

    def forward(self, z, base, *, pin_at_inference=False):
        if base.shape != (len(z), 512, 4) or z.shape[1:] != (32, 256):
            raise ValueError("Need an isolated 32-row state and its own reconstruction")
        delta, features = candle_features(base)
        piece = price_patches(features)
        base_ends = base[:, 31::32, 3]
        move = base_ends @ self.a.T
        fixed = torch.cat([self.bounds, self.length.log2()[:, None] / 4], 1).expand(
            len(z), -1, -1
        )
        meta = torch.cat(
            [
                fixed,
                torch.asinh(move[:, :, None] / 50),
                torch.asinh(base_ends[:, None, -1:] / 100).expand(-1, 31, -1),
            ],
            -1,
        )
        if self.arm == "price":
            # No latent information, only prices already accessible to the former decoder.
            mem = base.new_zeros(len(z), 31, 256)
        else:
            mem = z[:, TREE[:31]].float()
        hidden = self.project(torch.cat([mem, piece, meta], 2))
        for block in self.context:
            hidden = block(hidden)
        votes = self.vote(hidden).squeeze(-1) * self.length.sqrt() * 10
        if pin_at_inference:
            if self.training or self.arm != "free":
                raise ValueError("Evaluation-only intervention on the free head")
            inverse = system(True)[1].to(votes)
        else:
            inverse = self.inv
        ends = votes @ inverse.T
        shrink = -delta * torch.sigmoid(
            self.denoise(features.transpose(1, 2)).squeeze(1)
        )
        return rebuild(base, ends, shrink), votes, ends


def objectives(output, base, y):
    pred, votes, _ = output

    def huber(e):
        return F.smooth_l1_loss(e, torch.zeros_like(e), reduction="none")

    # Supervise local votes before the solve, including votes in constrained arms.
    res = y[:, 31::32, 3] - base[:, 31::32, 3]
    res = F.pad(res, (1, 0))
    terms = []
    for k in (16, 8, 4, 2, 1):
        terms.append((res[:, k::k] - res[:, :-k:k]) / math.sqrt(k))
    target = torch.cat(terms, 1)
    scale = torch.tensor([math.sqrt(j - i) for i, j in RANGES], device=y.device)
    vote = huber((votes / scale - target) / 10).mean()
    price = huber((pred - y) / 10).mean()
    ends = huber((pred[:, [255, 511], 3] - y[:, [255, 511], 3]) / 15).mean()
    d = y[:, :, 3].diff(dim=1)
    p = pred[:, :, 3].diff(dim=1)

    def per_window(err, mask):
        return ((err * mask).sum(1) / mask.sum(1).clamp_min(1)).mean()

    active = d.abs() > CFG["deadband"]
    change = huber((p - d) / 2)
    flip = active[:, 1:] & active[:, :-1] & (d[:, 1:] * d[:, :-1] < 0)
    motion = 0.5 * per_window(change, active) + 0.5 * per_window(
        (change[:, :-1] + change[:, 1:]) / 2, flip
    )
    quiet = per_window(huber((p - d) / 0.5), ~active)
    return torch.stack([price, vote, ends, motion, quiet])
