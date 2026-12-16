"""Only synthetic unit lattices enter this module in the CPU screen."""

import math
import torch
from torch import nn
import torch.nn.functional as F


def transform(x):
    """Input is already a single visible piece on its own integer grid."""
    o, h, low, c = x.unbind(-1)

    def change(y):
        return torch.diff(y, dim=1, prepend=y[:, :1])

    dc = torch.cat([(c - o)[:, :1], torch.diff(c, dim=1)], 1)
    return torch.stack([dc, h - c, c - low, o - c, change(h), change(low)], -1)


class Local(nn.Module):
    def __init__(self, inputs, width, outputs):
        super().__init__()
        self.start = nn.Linear(inputs, width)
        self.update = nn.Sequential(
            nn.Linear(width * 3, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.out = nn.Linear(width, outputs)

    def forward(self, x):
        h = F.silu(self.start(x))
        lag = F.pad(h, (0, 0, 2, 0))
        return self.out(h + self.update(torch.cat([h, lag[:, 1:-1], lag[:, :-2]], -1)))


def unpack(p):
    a = p.long()
    if p.dtype != torch.uint8 or (a > 251).any():
        raise ValueError("invalid byte")
    return torch.stack(
        [a // 84 - 1, (a // 28) % 3 - 1, (a % 28) // 4 - 3, (a // 2) % 2, a % 2], -1
    ).float()


class Context(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.heads = 2
        d = width // self.heads
        assert d % 2 == 0
        self.qkv = nn.Linear(width, 3 * width)
        self.mix = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)
        self.ff = nn.Sequential(
            nn.Linear(width, width * 2), nn.SiLU(), nn.Linear(width * 2, width)
        )
        self.register_buffer(
            "frequency", 10000.0 ** (-torch.arange(0, d, 2).float() / d)
        )

    def forward(self, h):
        b, t, d = h.shape
        q, k, v = (
            self.qkv(self.norm(h))
            .reshape(b, t, 3, self.heads, -1)
            .permute(2, 0, 3, 1, 4)
        )
        angle = torch.arange(t, device=h.device)[:, None] * self.frequency

        def rotate(a):
            x, y = a[..., ::2], a[..., 1::2]
            return torch.stack(
                [x * angle.cos() - y * angle.sin(), y * angle.cos() + x * angle.sin()],
                -1,
            ).flatten(-2)

        # All rows are in a single finished window. A shorter prefix is re-encoded separately.
        attn = F.scaled_dot_product_attention(rotate(q), rotate(k), v)
        h = h + self.mix(attn.transpose(1, 2).reshape(b, t, d))
        return h + self.ff(h)


class Memory(nn.Module):
    def __init__(self, width=24):
        super().__init__()
        self.write = Local(6, width, 3)
        # Start at the safe hand-coded initializer but keep an open writer gradient.
        with torch.no_grad():
            self.write.out.weight.zero_()
            self.write.out.bias.zero_()
        self.local = Local(6, width, width)
        self.context = Context(width)
        self.decode = nn.Linear(width, 4)
        self.delta = nn.Linear(5, 4, bias=False)
        self.masked = nn.Linear(width, 4)
        self.proj = nn.Linear(width, 12)
        self.process = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 4))

    def encode(self, x):
        f = transform(x)
        guard = f[..., 4:].sign()
        raw = f[..., :3]
        # The fixed ordinal portion cannot be overwritten. Round has an STE.
        anchor = torch.cat([raw[:, :, :1].clamp(-3, 3), raw[:, :, 1:].clamp(0, 1)], -1)
        proposed = anchor + 0.95 * self.write(torch.asinh(f).clamp(-8, 8)).tanh()
        continuous = torch.cat(
            [proposed[:, :, :1].clamp(-3, 3), proposed[:, :, 1:].clamp(0, 1)], -1
        )
        dc, top, bottom = continuous.round().long().unbind(-1)
        code = (
            28 * ((guard[..., 0].long() + 1) * 3 + guard[..., 1].long() + 1)
            + 4 * (dc + 3)
            + 2 * top
            + bottom
        )
        byte = code.to(torch.uint8)
        hard = unpack(byte)
        state = torch.cat(
            [hard[:, :, :2], hard[:, :, 2:] + (proposed - proposed.detach())], -1
        )
        return byte, state

    def read(self, z, visible=None):
        if visible is None:
            visible = torch.ones_like(z[:, :, :1])
        return self.context(self.local(torch.cat([z, visible], -1)))

    def local_prices(self, h, z):
        # A decoder sees the saved alphabet alone. No access to the true price path.
        a = self.decode(h)
        dc = z[:, :, 2] + a[:, :, 0]
        upper = (1.4 * z[:, :, 3] + a[:, :, 1]).clamp_min(0)
        lower = (1.4 * z[:, :, 4] + a[:, :, 2]).clamp_min(0)
        op = (-dc + a[:, :, 3]).clamp(min=-lower, max=upper)
        return torch.stack([dc, upper, lower, op], -1)

    def comparisons(self, history, segment, full):
        # A single shared comparator is used for every reference length.
        hi, lo = (
            (history[:, :, 1], history[:, :, 2])
            if full
            else (history[:, :, 0], history[:, :, 0])
        )
        h, low = (
            (segment[:, :, 1], segment[:, :, 2])
            if full
            else (segment[:, :, 0], segment[:, :, 0])
        )
        c = segment[:, :, 0]
        above = hi.amax(1, keepdim=True)
        below = lo.amin(1, keepdim=True)
        d = torch.stack([h - above, c - above, below - low, below - c], dim=-1)
        return (d - 0.5) * 2 + self.process(torch.asinh(d))

    def observation(self, x, start, length):
        # Re-anchor and encode both visible pieces independently. No hidden bar
        # or scale computed from the hidden span is an input.
        def piece(v):
            a = v.long() - v[:, :1, :1].long()
            # Synthetic data have a declared unit. Visible parts also work on arbitrary grids.
            b = a.flatten(1).abs()
            while b.size(1) > 1:
                if b.size(1) % 2:
                    b = F.pad(b, (0, 1))
                b = torch.gcd(b[:, ::2], b[:, 1::2])
            return self.encode(a.float() / b.clamp_min(1)[:, :, None])[1]

        left = piece(x[:, :start])
        right = piece(x[:, start + length :])
        z = torch.cat([left, left.new_zeros(len(x), length, 5), right], 1)
        mask = torch.ones_like(z[:, :, :1])
        mask[:, start : start + length] = 0
        return self.read(z, mask)


def synthetic(batch, n, rng):
    """Independent chart parents. No historical quotes or weights."""

    def randint(a, b):
        return torch.randint(a, b, (batch, n), generator=rng)

    step = randint(-2, 3) + randint(-1, 2)
    step += randint(0, 29).eq(0) * randint(-6, 7)
    c = 10000 + step.cumsum(1)
    o = c - step
    upper = randint(0, 3) * randint(0, 2)
    lower = randint(0, 3) * randint(0, 2)
    return torch.stack(
        [o, torch.maximum(o, c) + upper, torch.minimum(o, c) - lower, c], -1
    ).float()


def wave(y):
    return torch.stack(
        [
            y[..., 0].cumsum(1),
            y[..., 0].cumsum(1) + y[..., 1],
            y[..., 0].cumsum(1) - y[..., 2],
        ],
        -1,
    )


def target(history, seg, full):
    c = seg[:, :, 0]
    hi, lo = (
        (history[:, :, 1], history[:, :, 2])
        if full
        else (history[:, :, 0], history[:, :, 0])
    )
    h, low = (seg[:, :, 1], seg[:, :, 2]) if full else (c, c)
    top = hi.amax(1, keepdim=True)
    bottom = lo.amin(1, keepdim=True)
    return torch.stack([h > top, c > top, low < bottom, c < bottom], -1).float()


def objective(model, parent, full, step):
    x = torch.cat([parent[:, :-1], parent[:, 1:]], 0)
    batch = len(parent)
    t = transform(x)[..., :4]
    n = x.size(1)
    byte, z = model.encode(x)
    h = model.read(z)
    p = model.local_prices(h, z)
    plain = F.smooth_l1_loss
    # Same five groups. The last group switches which price fields define the comparison.
    content = plain(p, t)
    path = wave(p) - wave(t)
    for k in (4, 16):
        content = content + plain(
            (path[:, k:] - path[:, :-k]) / math.sqrt(k), torch.zeros_like(path[:, k:])
        )
    delta = plain(model.delta(z[batch:] - z[:batch]), t[batch:] - t[:batch])
    width = n // 8
    left = width + step % (n // 4)
    right = n - 2 * width - step % (n // 4)
    a = model.observation(x[batch:], left, width)
    b = model.observation(x[batch:], right, width)
    # Fixed lattice unit labels in the synthetic harness.
    mask = 0.5 * (
        plain(model.masked(a[:, left : left + width]), t[batch:, left : left + width])
        + plain(
            model.masked(b[:, right : right + width]), t[batch:, right : right + width]
        )
    )

    def embedding(v):
        return F.normalize(model.proj(v.mean(1)), dim=1)

    logits = embedding(a) @ embedding(b).T / 0.10
    labels = torch.arange(batch, device=x.device)
    sim = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
    path_pred = wave(p)
    path_true = wave(t)
    rel = []
    for k in (4, 8, 16):
        # Contiguous pairs of intervals, last incomplete pair ignored.
        def segments(data):
            return data[:, : n // (2 * k) * (2 * k)].reshape(-1, 2 * k, 3).chunk(2, 1)

        scores = model.comparisons(*segments(path_pred), full)
        y = target(*segments(path_true), full)
        rel.append(F.binary_cross_entropy_with_logits(scores, y))
    rel = torch.stack(rel).mean()
    return torch.stack([content, delta, mask, sim, rel]), byte, z
