"""Minimal architecture test. Synthetic examples only. No market input API in main()."""

import json
import torch
from torch import nn
from torch.nn import functional as F
from .qualify import ROOT, check

LAGS = (2, 4, 6, 8, 10, 12, 14, 16, 20, 24)


def fake(gen, count):
    # Legal log-bp candles with no reference to actual prices.
    def draw(*size):
        return torch.randn(*size, generator=gen)

    vol = (0.5 * draw(count, 1)).exp().clamp(0.25, 4)
    d = draw(count, 512) * vol
    mask = torch.rand(count, 512, generator=gen) < 0.18
    d[mask] = 0
    c = d.cumsum(1)
    o = c - d
    u = draw(count, 512).abs() * vol
    low = draw(count, 512).abs() * vol
    return torch.stack([o, torch.maximum(c, o) + u, torch.minimum(c, o) - low, c], 2)


def factors(x):
    o, h, low, c = x.unbind(-1)
    return torch.stack(
        [
            h - torch.maximum(o, c),
            torch.relu(o - c),
            torch.minimum(o, c) - low,
            torch.relu(c - o),
        ],
        -1,
    )


def lag_fields(x):
    # Exact contributions at each separation. These are not the test range summaries.
    a = factors(x)
    prev = F.pad(a, (0, 0, 24, 0)).unfold(1, 25, 1)[..., :-1].flip(-1)
    cross = (
        prev[:, :, ::2] * a[:, :, 1::2, None] - prev[:, :, 1::2] * a[:, :, ::2, None]
    )
    high = x[:, :, 1]
    low = x[:, :, 2]
    hi = F.pad(high, (24, 0), value=-1e20).unfold(1, 25, 1)[:, :, :-1].flip(-1)
    lo = F.pad(low, (24, 0), value=1e20).unfold(1, 25, 1)[:, :, :-1].flip(-1)
    extent = torch.stack([hi - low[:, :, None], high[:, :, None] - lo], 2).relu()
    return cross, extent


def target(x, s, e, k):
    # Direct enumeration on a slice; independent of how the writer aggregates patches.
    v = x[:, s:e]
    a = factors(v)
    m = 0
    down = up = v[:, 0, 0].new_zeros(len(v))
    for i in range(1, k + 1):
        m = m + (a[:, :-i, ::2] * a[:, i:, 1::2] - a[:, :-i, 1::2] * a[:, i:, ::2]).sum(
            1
        )
        down = torch.maximum(down, (v[:, :-i, 1] - v[:, i:, 2]).amax(1))
        up = torch.maximum(up, (v[:, i:, 1] - v[:, :-i, 2]).amax(1))
    return m, torch.stack([down, up], 1)


class Write(nn.Module):
    """A test of a query-independent 256-number bottleneck, no fixed coordinate semantics."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(96, 96), nn.SiLU(), nn.Linear(96, 8))
        self.skip = nn.Linear(96, 8, bias=False)

    def forward(self, x):
        cross, exc = lag_fields(x)
        order = cross.reshape(len(x), 32, 16, 2, 24).sum(2)
        amount = exc.reshape(len(x), 32, 16, 2, 24).amax(2)
        u = torch.asinh(torch.cat([order, amount], 2).flatten(2) / 5)
        z = self.net(u) + self.skip(u)
        return z.flatten(1).half()


class Read(nn.Module):
    def __init__(self):
        super().__init__()
        self.sign = nn.Linear(8, 32)
        self.size = nn.Linear(8, 32)
        self.query = nn.Sequential(nn.Linear(3, 48), nn.SiLU(), nn.Linear(48, 128))

    def forward(self, z, s, e, k):
        if z.shape[1:] != (256,) or z.dtype != torch.float16 or not 0 <= s < e <= 512:
            raise ValueError("Need one FP16 state and valid native offsets")
        m = z.float().unflatten(1, (32, 8))
        p = torch.arange(32, device=z.device) * 16
        t = ((p + 16).clamp(max=e) - p.clamp(min=s)).clamp_min(0) / 16
        code = z.new_tensor(
            [k / 24, (k / 24) ** 0.5, (k / 24) ** 2], dtype=torch.float32
        )
        w = self.query(code).reshape(4, 32)
        # Overlap-weighted sum for order; a separate max for price excursion.
        order = (self.sign(m) @ w[:2].T * t[None, :, None]).sum(1)
        continuous = (
            (self.size(m) @ w[2:].T).masked_fill(t[None, :, None] == 0, -1e9).amax(1)
        )
        return order, F.softplus(continuous)


def toy(seed, steps=384):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 320)
    fixed = fake(torch.Generator().manual_seed(921), 128)
    model, head = Write(), Read()
    optim = torch.optim.AdamW([*model.parameters(), *head.parameters()], lr=0.003)

    def measure():
        with torch.no_grad():
            z = model(fixed)
            y = target(fixed, 403, 512, 7)[0]
            a = target(fixed, 403, 512, 13)[1]
            p = head(z, 403, 512, 7)[0]
            h = head(z, 403, 512, 13)[1]
            wrong = head(z, 163, 272, 7)[0]

            def right(v):
                return float(((v * y) > 0).float().mean())

            return dict(
                bytes=z[0].numel() * z.element_size(),
                correct=right(p),
                other_interval=right(wrong),
                other_field=right(p.flip(1)),
                wrong_state=right(p.roll(1, 0)),
                mae=float((a - h).abs().mean()),
                fixed_mean=float((a - a.mean(0)).abs().mean()),
            )

    initial = measure()
    stats = []
    for i in range(steps):
        x = fake(gen, 12)
        start = int(torch.randint(0, 379, (1,), generator=gen))
        end = start + int(torch.randint(71, 134, (1,), generator=gen))
        k = LAGS[int(torch.randint(len(LAGS), (1,), generator=gen))]
        y, amp = target(x, start, end, k)
        z = model(x)
        p, h = head(z, start, end, k)
        ls = F.softplus(-p * y.sign()).mean()
        lc = F.smooth_l1_loss(h.log1p(), amp.log1p())
        if i in (0, steps - 1):
            a, b = [
                torch.autograd.grad(obj, model.skip.weight, retain_graph=True)[0]
                for obj in (ls, lc)
            ]
            stats.append(
                [
                    float(a.norm()),
                    float(b.norm()),
                    float(F.cosine_similarity(a.flatten(), b.flatten(), dim=0)),
                ]
            )
        optim.zero_grad()
        (ls + lc).backward()
        torch.nn.utils.clip_grad_norm_(
            [*model.parameters(), *head.parameters()], 1.0, error_if_nonfinite=True
        )
        optim.step()
    return dict(initial=initial, after=measure(), gradients=stats, steps=steps)


if __name__ == "__main__":
    torch.set_num_threads(2)
    sealed = json.loads((ROOT / "release.json").read_text())
    for k, h in sealed["files"].items():
        check(ROOT / k, h)
    print(json.dumps({s: toy(s) for s in (42, 43)}, allow_nan=False))
