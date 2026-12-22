"""Independent analysis and synthesis transforms, for generated sequences only."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class Rotate(nn.Module):
    """Small learned orthogonal maps. No sharing between analysis and synthesis."""
    def __init__(self, n):
        super().__init__()
        self.raw = nn.Parameter(.22 * torch.randn(n, n))

    def forward(self, x):
        k = (self.raw - self.raw.T) / math.sqrt(len(self.raw))
        return x @ torch.linalg.matrix_exp(k)


def rope(x):
    n, d = x.shape[-2:]
    freq = 10000. ** (-torch.arange(0, d, 2, dtype=x.dtype, device=x.device) / d)
    phase = torch.arange(n, dtype=x.dtype, device=x.device)[:, None] * freq
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a * phase.cos() - b * phase.sin(),
                        b * phase.cos() + a * phase.sin()), -1).flatten(-2)


class Lift(nn.Module):
    """Pre-normalized attention and FFN act on alternating halves. No state norm."""
    def __init__(self, channels, width, causal, contextual):
        super().__init__()
        self.width = width
        self.causal, self.contextual = causal, contextual
        c = channels // 2
        self.in_proj = nn.Linear(c, width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out_proj = nn.Linear(width, c, bias=False)
        self.mlp = nn.Sequential(nn.Linear(c, width), nn.GELU(), nn.Linear(width, c))
        self.norm = nn.LayerNorm(width)

    def forward(self, x, visible, strength=1.):
        if strength == 0.:
            return x
        batch, size, dim = x.shape
        if size == 512:  # each parent of the final expansion has eight children
            x = x.reshape(-1, 8, dim)
            visible = visible.reshape(-1, 8)
        n = x.shape[1]
        a, b = x.chunk(2, -1)
        h = self.qkv(self.norm(self.in_proj(a))).reshape(len(x), n, 3, -1, 16)
        q, k, v = h.permute(2, 0, 3, 1, 4).unbind()
        q, k = rope(q), rope(k)
        scores = q @ k.transpose(-1, -2) / 4.
        valid = visible[:, None, None, :]
        if self.causal:
            valid = valid & torch.ones(n, n, dtype=torch.bool, device=x.device).tril()
        # Empty padding queries are discarded. Use a finite sentinel to avoid 0/0.
        if self.contextual:
            z = scores.masked_fill(~valid, -1e4).softmax(-1) @ v
        else:
            # Token-local alternative. Keep Q, K and V trainable and the same score tensor.
            z = scores.diagonal(dim1=-2, dim2=-1).sigmoid()[..., None] * v
        z = z.transpose(1, 2).reshape(len(x), n, self.width)
        m = visible.unsqueeze(-1)
        b = b + (.1 * strength) * self.out_proj(z) * m
        a = a + (.1 * strength) * self.mlp(b) * m
        return torch.cat((a, b), -1).reshape(batch, size, dim)


class Hierarchy(nn.Module):
    def __init__(self, widths, encode, contextual):
        super().__init__()
        self.encode = encode
        self.fields = Rotate(4)
        self.time = nn.ModuleList(Rotate(8) for _ in range(3))
        self.blocks = nn.ModuleList(Lift(d, w, encode, contextual)
                                    for d, w in zip((4, 32, 256), widths))

    @staticmethod
    def active(lengths, n):
        # Right-aligned prefix. The oldest partially filled group is visible.
        return (n - torch.arange(n, device=lengths.device) - 1) * (512 // n) < lengths[:, None]

    def forward(self, x, lengths, strength=1.):
        if self.encode:
            x = self.fields(x * self.active(lengths, 512)[..., None])
            for rotate, block in zip(self.time, self.blocks):
                b, n, d = x.shape
                x = block(x, self.active(lengths, n), strength)
                x = rotate(x.reshape(b, n // 8, 8, d).transpose(2, 3))
                x = x.transpose(2, 3).reshape(b, n // 8, d * 8)
            return x.flatten(1)
        # No encoder features, teacher forcing, previous predictions or other embeddings.
        x = x.reshape(-1, 1, 2048)
        for k in (2, 1, 0):
            b, n, d = x.shape
            x = self.time[k](x.reshape(b, n, 8, d // 8).transpose(2, 3))
            x = x.transpose(2, 3).reshape(b, n * 8, d // 8)
            valid = self.active(lengths, n * 8)
            x = self.blocks[k](x * valid[..., None], valid, strength)
        return self.fields(x)


def local_fields(x, lengths):
    mask = Hierarchy.active(lengths, 512)
    first = mask & (mask.long().cumsum(1) == 1)
    r, gap, u, l = x.unbind(-1)
    # First open is fixed by the price origin. Negative wick predictions still incur loss.
    return torch.stack((r, gap.masked_fill(first, 0.), u, l), -1) * mask[..., None]


def levels(x):
    r, gap, u, l = x.unbind(-1)
    c = r.cumsum(-1)
    o = c - r + gap
    return torch.stack((o, torch.maximum(o, c) + u.clamp_min(0.),
                        torch.minimum(o, c) - l.clamp_min(0.), c), -1)


def prefix(x, t):
    """From original paths (batch,512,4) get prefixes, in chronological order."""
    j = torch.arange(512, device=t.device) - 512 + t[:, None]
    return x[torch.arange(len(t), device=t.device)[:, None], j.clamp_min(0)] * (j >= 0)[..., None]


def masses():
    w = torch.arange(512, 0, -1).double().reciprocal() / 512
    p = .75 * w.cumsum(0) + .25 / 512
    return w, p


def history_loss(out, target, t):
    # Importance sample t, supervise every valid i. Each historical position has equal total weight.
    w, p = masses()
    i = t[:, None] + torch.arange(-512, 0)  # zero-based index in the original prefix
    error = out - target
    count = 4 - (i == 0).float()
    metric = error.square().sum(-1) / count + error[..., 0].cumsum(1).square() / 512
    weights = (w[i.clamp_min(0)] * (i >= 0) / p[t - 1, None]).to(metric)
    return (metric * weights).sum(1).mean()
