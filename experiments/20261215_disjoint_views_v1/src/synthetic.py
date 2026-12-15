"""Paired CPU stress test. Internally generated floating point candles only."""

import hashlib
import json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

C = json.loads(
    (Path(__file__).resolve().parents[1] / "configs/inputs.json").read_text()
)


def sample(gen, b, hard):
    # A smooth synthetic background. Motifs are real-valued random bridges.
    def normal(*dims):
        return torch.randn(*dims, generator=gen)

    def draw(n, *dims):
        return torch.randint(n, dims, generator=gen)

    start = draw(160, b) + 16
    end = draw(160, b) + 272
    grid = torch.arange(64)
    ids = torch.stack([start, end], 1)[:, :, None] + grid

    def prices(level):
        body = normal(*level.shape) * 0.045
        w = normal(*level.shape).abs() * 0.08
        return torch.stack(
            [level, level + body.relu() + w, level - (-body).relu() - w, level + body],
            -1,
        )

    x = prices(normal(b, 512).cumsum(1) * 0.025)

    def bridge():
        path = normal(b, 64).cumsum(1) / 4
        return prices(path - path[:, :1] - (path[:, -1:] - path[:, :1]) * (grid / 63))

    a = bridge()
    if hard:
        # Internal half swap with fixed exterior. Both views preserve their respective bags.
        q = torch.cat([grid[:8], grid[32:56], grid[8:32], grid[56:]])
        c = a[:, q]
    else:
        c = bridge()
    x[torch.arange(b)[:, None, None], ids] = torch.stack([a, c], 1)
    return x, ids


def views(x, ids, phase=0):
    # Two of eight, guard, two of eight, guard. Common relative phases for both cards.
    row = torch.arange(len(x))[:, None, None]
    ar = torch.arange(ids.size(-1))
    left = (ar - phase) % 8 < 2
    right = (ar - phase - 4) % 8 < 2
    mask = torch.ones_like(x[:, :, :1])
    mask[row, ids] = left.float()[:, None]
    visible = torch.cat([x * mask, mask], -1)
    card = x[row, ids[:, :, right]]
    card = card - card.mean((2, 3), keepdim=True)
    card = card / (card.square().mean((2, 3), keepdim=True) + 1e-6).sqrt()
    return visible, card


class Prototype(nn.Module):
    def __init__(self):
        super().__init__()
        self.writer = nn.Sequential(
            nn.Conv1d(5, 24, 5, padding=2),
            nn.SiLU(),
            nn.Conv1d(24, 32, 16, 8, 4),
            nn.SiLU(),
            nn.Conv1d(32, 4, 1),
        )
        self.out = nn.Sequential(nn.Linear(4, 48), nn.SiLU(), nn.Linear(48, 8 * 4))
        self.query = nn.Sequential(nn.Linear(32, 64), nn.SiLU(), nn.Linear(64, 24))
        self.local = nn.Sequential(nn.Linear(4, 32), nn.SiLU(), nn.Linear(32, 24))
        self.clock = nn.Parameter(torch.randn(16, 24) * 0.4)
        self.key = nn.Linear(24, 24)

    def encode(self, x):
        return (
            self.writer(x.transpose(1, 2))
            .transpose(1, 2)
            .contiguous()
            .reshape(len(x), 256)
            .half()
        )

    def read(self, z, ids):
        # Sample relative coordinates of the requested span from the dequantized address grid.
        assert z.ndim == 2 and z.shape[1] == 256 and z.dtype == torch.float16
        mids = (ids[:, :, :1] + (torch.arange(8) + 0.5) * ids.size(-1) / 8 - 4) / 8
        ix = mids.clamp(0, 63)
        m = z.float().reshape(len(z), 64, 4)
        row = torch.arange(len(z))[:, None, None]
        left = ix.long()
        val = torch.lerp(
            m[row, left], m[row, (left + 1).clamp_max(63)], (ix - left)[..., None]
        )
        return F.normalize(self.query(val.flatten(2)), dim=-1)

    def cards(self, x, ordered):
        loc = self.local(x)
        time = self.clock if ordered else self.clock.mean(0, keepdim=True)
        return F.normalize(self.key((loc * (1 + time)).mean(2)), dim=-1)

    def forward(self, x, ids, ordered, phase):
        a, b = views(x, ids, phase)
        clean = self.encode(torch.cat([x, torch.ones_like(x[:, :, :1])], -1))
        y = self.out(clean.float().reshape(len(x), 64, 4)).reshape_as(x)
        price = (
            F.smooth_l1_loss(y, x) + F.smooth_l1_loss(y.diff(dim=1), x.diff(dim=1))
        ) / 2
        q = self.read(self.encode(a), ids)
        k = self.cards(b, ordered)
        margin = ((q[:, 0] - q[:, 1]) * (k[:, 0] - k[:, 1])).sum(-1)
        match = F.softplus(-margin / 0.2).mean()
        return price, match, margin, clean


def norm(g):
    return sum(u.detach().square().sum() for u in g).sqrt()


def fingerprint(m):
    return hashlib.sha256(
        b"".join(t.detach().numpy().tobytes() for t in m.parameters())
    ).hexdigest()


@torch.no_grad()
def score(m, data, ordered):
    x, ids = data
    p, _, margin, z = m(x, ids, ordered, 0)
    a, card = views(x, ids)
    k = m.cards(card, ordered)

    def quality(z, ij):
        q = m.read(z, ij)
        d = ((q[:, 0] - q[:, 1]) * (k[:, 0] - k[:, 1])).sum(-1)
        # Count ties conservatively around floating point round-off.
        return float(0.5 + 0.5 * ((d > 1e-5).float() - (d < -1e-5).float()).mean())

    blind = m.encode(a)
    return dict(
        price=float(p),
        bytes=z.element_size() * z.size(1),
        masked=quality(blind, ids),
        clean=quality(z, ids),
        wrong=quality(blind.roll(1, 0), ids),
        swapped=quality(blind, ids.flip(1)),
        clean_wrong=quality(z.roll(1, 0), ids),
        rms=float(margin.square().mean().sqrt()),
    )


def run(seed):
    torch.manual_seed(seed)
    import copy

    first = Prototype()
    nets = [copy.deepcopy(first) for _ in range(2)]
    assert all(fingerprint(m) == fingerprint(first) for m in nets)
    optim = [torch.optim.AdamW(m.parameters(), lr=0.002, foreach=False) for m in nets]
    gen = torch.Generator().manual_seed(seed + 2000)
    dev = sample(torch.Generator().manual_seed(seed + 3000), 256, True)
    report = dict(
        initial=fingerprint(first),
        before=[score(m, dev, i == 1) for i, m in enumerate(nets)],
    )
    calibrated = [None, None]
    track = []
    for step in range(C["updates"]):
        x, ids = sample(gen, 16, False)
        phase = step % 8
        audit = []
        for i, (m, opt) in enumerate(zip(nets, optim)):
            opt.zero_grad(set_to_none=True)
            price, match, _, _ = m(x, ids, i == 1, phase)
            # Both losses active on every update. Equalize gradient norms of the shared encoder.
            params = tuple(m.writer.parameters())
            gp = torch.autograd.grad(price, params, retain_graph=True)
            gm = torch.autograd.grad(match, params, retain_graph=True)
            ns = torch.stack([norm(gp), norm(gm)])
            if not torch.isfinite(ns).all() or ns.min() <= 0:
                raise ArithmeticError("No gradient")
            calibrated[i] = ns if step == 0 else 0.95 * calibrated[i] + 0.05 * ns
            f = calibrated[i].reciprocal()
            f = f / f.sum()
            if step in (0, C["updates"] - 1):
                cos = sum((u * v).sum() for u, v in zip(gp, gm)) / ns.prod()
                audit.append(dict(norm=ns.tolist(), cos=float(cos), weights=f.tolist()))
            (f[0] * price + f[1] * match).backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        if audit:
            track.append(audit)
    report.update(
        after=[score(m, dev, i == 1) for i, m in enumerate(nets)], audit=track
    )
    return report


if __name__ == "__main__":
    import sys

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    res = {k: run(k) for k in C["seeds"]}
    with Path(sys.argv[1]).open("x") as f:
        json.dump(res, f, indent=2, allow_nan=False)
    print(json.dumps(res))
