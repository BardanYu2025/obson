"""Small independent probes. All learned transformations fit on calibration only."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .identity import CFG

KINDS = ("linear", "mlp", "transformer")
WIDTH = 4093
ADDR = 32


class Tiny(nn.Module):
    # No assumed temporal order within z. Four learned projections of the whole vector.
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(WIDTH + ADDR, 64)
        self.norm = nn.LayerNorm(16)
        self.qkv = nn.Linear(16, 48)
        self.out = nn.Linear(16, 16)
        self.ff = nn.Sequential(
            nn.LayerNorm(16), nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 16)
        )
        self.pred = nn.Linear(64, 3)

    def forward(self, x):
        z = self.embed(x).reshape(-1, 4, 16)
        q, k, v = self.qkv(self.norm(z)).chunk(3, -1)
        a = (q @ k.transpose(1, 2) / 4.0).softmax(-1)
        z = z + self.out(a @ v)
        return self.pred((z + self.ff(z)).flatten(1))


def new(kind, seed, device):
    torch.manual_seed(seed)
    if kind == "transformer":
        head = Tiny()
    elif kind == "mlp":
        head = nn.Sequential(nn.Linear(WIDTH + ADDR, 64), nn.GELU(), nn.Linear(64, 3))
    elif kind == "linear":
        head = nn.Linear(WIDTH + ADDR, 3)
    else:
        raise KeyError(kind)
    return head.to(device)


def weight_matrix(y, cell):
    # y=0 denotes an excluded tie. The natural high/low tasks also balance net direction.
    w = np.zeros(y.shape, dtype=np.float32)
    for j in range(y.shape[1]):
        c = cell[:, j]
        keep = y[:, j] != 0
        u, n = np.unique(c[keep], return_counts=True)
        if len(u) < 2:
            raise ValueError("empty label contrast")
        for a, b in zip(u, n):
            w[keep & (c == a), j] = len(y) / (len(u) * b)
    return w


def fit(kind, seed, device, x, y, w, addr, epochs=None):
    # x is a plain CPU array. No encoder graph exists here.
    if epochs is None:
        epochs = CFG["epochs"]
    a = torch.as_tensor(x, dtype=torch.float32, device=device)
    target = torch.as_tensor(y, dtype=torch.float32, device=device)
    weight = torch.as_tensor(w, dtype=torch.float32, device=device)
    mid = a.mean(0)
    s = (a - mid).square().mean().sqrt()
    if not (s > 0):
        raise ValueError("constant calibration inputs")
    a = join(a, mid, s, addr)
    head = new(kind, seed, device)
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=CFG["probe_lr"], weight_decay=0.01, foreach=False
    )
    rng = np.random.default_rng(seed)
    history = []
    for e in range(epochs):
        ix = torch.as_tensor(rng.permutation(len(x)), device=device)
        total = torch.zeros((), device=device)
        for ids in ix.split(CFG["batch"]):
            optimizer.zero_grad(set_to_none=True)
            logits = head(a[ids])
            loss = (F.softplus(-logits * target[ids]) * weight[ids]).mean()
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(ids)
        history.append(float(total / len(x)))
    if not np.isfinite(history).all():
        raise FloatingPointError("nonfinite fit")
    return head.eval(), mid, s, history


def join(a, mid, s, addr):
    loc = torch.as_tensor(addr, dtype=torch.float32, device=a.device)
    return torch.cat(((a - mid) / s, loc), 1)


@torch.no_grad()
def predict(fit, x, addr):
    head, mid, s, _ = fit
    scores = []
    for start in range(0, len(x), 512):
        a = torch.as_tensor(
            x[start : start + 512], dtype=torch.float32, device=mid.device
        )
        scores.append(head(join(a, mid, s, addr[start : start + 512])).cpu().numpy())
    y = np.concatenate(scores)
    if not np.isfinite(y).all():
        raise FloatingPointError("nonfinite predictions")
    return y


def state(fit):
    head, mid, s, _ = fit
    return dict(
        parameters={k: v.cpu() for k, v in head.state_dict().items()},
        mean=mid.cpu(),
        scale=s.cpu(),
    )


def restore(saved, kind, device):
    head = new(kind, 0, device)
    head.load_state_dict(saved["parameters"])
    return head.eval(), saved["mean"].to(device), saved["scale"].to(device), []


def hits(scores, y):
    return scores * y > 0


def report(scores, y, cells, quartet):
    hit = hits(scores, y)
    out = {}
    for j in range(3):
        key = (
            ("same", "early", "late")[j]
            if quartet
            else ("first256", "whole512", "opposite_halves")[j]
        )
        ok = y[:, j] != 0
        out[key] = dict(
            n=int(ok.sum()),
            accuracy=float(hit[ok, j].mean()),
            macro=float(
                np.mean(
                    [
                        hit[ok & (cells[:, j] == c), j].mean()
                        for c in np.unique(cells[ok, j])
                    ]
                )
            ),
        )
    if quartet:
        both = hit[:, 1:].all(1)
        fact_product = scores[:, 1] * scores[:, 2] * y[:, 0] > 0
        out.update(
            all_four=float(hit[:, 0].reshape(-1, 4).all(1).mean()),
            both_facts=float(both.reshape(-1, 4).all(1).mean()),
            product_all_four=float(fact_product.reshape(-1, 4).all(1).mean()),
        )
    return out


def intervals(base, ref, y, cells, block, quartet):
    # Contrast complete, paired windows on the same 28-day draws. One row per mother.
    _, index = np.unique(block, return_inverse=True)
    n = index.max() + 1
    rng = np.random.default_rng(CFG["bootstrap_seed"])
    draws = rng.multinomial(n, np.full(n, 1.0 / n), size=CFG["draws"])

    def diff(x, z):
        return x.astype(float) - z.astype(float)

    a, b = hits(base, y), hits(ref, y)
    if quartet:
        delta = diff(a[:, 0].reshape(-1, 4).all(1), b[:, 0].reshape(-1, 4).all(1))
        vals = draws @ np.bincount(index, weights=delta) / (draws @ np.bincount(index))
    else:
        means = []
        for c in range(4):
            ok = (y[:, 0] != 0) & (cells[:, 0] == c)
            den = draws @ np.bincount(index, weights=ok, minlength=n)
            if den.min() == 0:
                return None
            means.append(
                (
                    draws
                    @ np.bincount(
                        index, weights=ok * diff(a[:, 0], b[:, 0]), minlength=n
                    )
                )
                / den
            )
        vals = np.mean(means, 0)
    return np.quantile(vals, [0.025, 0.975]).tolist()
