"""Joint price memory. Reader inputs are derived only from a saved record."""

import math
from contextvars import ContextVar
from torch.utils.checkpoint import checkpoint as recompute
import torch
from torch import nn
import torch.nn.functional as F

N = 32

D, HEADS, DEPTH = N, 4, 2
FREQ = D // HEADS // 2
WIDTH = 8 * N
CONTENT = WIDTH - 3


def ortho(x):
    # Sign chosen so a matrix already on the Stiefel manifold is unchanged.
    q, r = torch.linalg.qr(x)
    return q * torch.where(r.diagonal() < 0, -1.0, 1.0)


def matrix(m, n):
    return nn.Parameter(nn.init.orthogonal_(torch.empty(m, n)))


class Joint(nn.Module):
    def __init__(self):
        super().__init__()
        self.time = matrix(N, N)
        self.fold = nn.ParameterList(
            [matrix(2 * D, D) for _ in range(int(math.log2(D // 8)))]
        )
        self.end = nn.Parameter(torch.randn(3, WIDTH) / math.sqrt(WIDTH))

    def matrices(self):
        return (
            ortho(self.time),
            [ortho(a) for a in self.fold],
            F.normalize(self.end, dim=1).unbind(),
        )

    @staticmethod
    def pack(h, matrices):
        q, folds, vectors = matrices
        h = q[:, -h.shape[1] :] @ h
        for b in folds:
            h = h.reshape(len(h), -1, 2 * D) @ b
        v = h.flatten(1)
        for w in vectors:
            v = v - 2 * (v @ w)[:, None] * w
        return v[:, :CONTENT].contiguous()

    @staticmethod
    def unpack(c, matrices):
        q, folds, vectors = matrices
        v = F.pad(c, (0, 3))
        for w in reversed(vectors):
            v = v - 2 * (v @ w)[:, None] * w
        h = v.reshape(len(v), -1, D)
        for b in reversed(folds):
            h = (h @ b.T).reshape(len(v), -1, D)
        return q.T @ h


def legacy_directed(s, mask):
    # i < k < j. Shift depends on i only, so it cancels in each quotient.
    u = s.masked_fill(~mask[0], -torch.inf)
    shift = u.detach().amax(-1, keepdim=True).nan_to_num(neginf=0.0)
    w = (u - shift).exp()

    def earlier(x):
        return x @ mask[0].to(x.dtype)

    denom = earlier(w)
    # A zero sum over a nonempty interval must fail, never silently become 0.
    denom = torch.where(mask[1], denom, 1.0)
    bias = earlier(w * (s - s.diagonal(dim1=-2, dim2=-1).unsqueeze(-2)))
    via = w @ (s * mask[0])
    return torch.where(mask[1], (bias + via) / denom - s, 0.0)


# Only the isolated failed-run reproduction may bypass the safety check.
observe_path = ContextVar("observe_path", default=None)
LOG_MARGIN = 32.0


def _bands(s, mask):
    # A row i serves all j>i+1. For a given j only i<k<j contribute.
    # Split destinations before the first usable high-scoring key. Columns
    # discarded for the next pass are outside every still-open interval.
    n = s.size(-1)
    at = torch.arange(n, device=s.device, dtype=torch.int32)
    edges = mask[0]
    upper = edges.to(s.dtype)
    diag = s.diagonal(dim1=-2, dim2=-1).unsqueeze(-2)
    link = s * edges
    pending = mask[1]
    allowed = edges & (at < n - 1)
    out = torch.zeros_like(s)
    for _ in range(n):
        with torch.no_grad():
            peak = s.masked_fill(~allowed, -torch.inf).amax(-1, keepdim=True)
            if _ == 0 and not torch.isfinite(s).all():
                raise FloatingPointError("nonfinite path input")
            peak = peak.masked_fill(~allowed.any(-1, keepdim=True), 0.0)
            first = torch.where(allowed & (s >= peak - LOG_MARGIN), at, n).amin(
                -1, keepdim=True
            )
            use = pending & (at > first)
        w = (s - peak).masked_fill(~allowed, -torch.inf).exp()
        den = torch.where(use, w @ upper, 1.0)
        num = (w * (s - diag)) @ upper + w @ link
        out = torch.where(use, num / den - s, out)
        pending = pending & ~use
        if not pending.any():
            return out
        allowed = allowed & (at < first) & pending.any(-1, keepdim=True)
    raise FloatingPointError("could not cover path intervals")


def directed(s, mask):
    if s.size(-1) < 3:
        return legacy_directed(s, mask)
    with torch.no_grad():
        # Every nonempty prefix includes i+1. The original expression is
        # safe if even this key has weight >= exp(-32) after the row shift.
        hi = s.masked_fill(~mask[0], -torch.inf).amax(-1)
        first = s.diagonal(offset=1, dim1=-2, dim2=-1)
        risk = (hi[..., :-2] - first[..., :-1] > LOG_MARGIN).any()
    if not risk:
        return legacy_directed(s, mask)
    if s.requires_grad and torch.is_grad_enabled():
        return recompute(_bands, s, mask, use_reentrant=False, preserve_rng_state=False)
    return _bands(s, mask)


def path(scores, mask):
    callback = observe_path.get()
    if callback is None:
        return directed(scores, mask) + directed(scores.flip((-2, -1)), mask).flip(
            (-2, -1)
        )
    return callback(scores, mask, "forward") + callback(
        scores.flip((-2, -1)), mask, "reverse"
    ).flip((-2, -1))


class FF(nn.Module):
    def __init__(self):
        super().__init__()
        self.fn = nn.Sequential(
            nn.RMSNorm(D, eps=1e-6), nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D)
        )
        self.fn[-1].weight.data.mul_((2 * DEPTH) ** -0.5)
        nn.init.zeros_(self.fn[-1].bias)

    def forward(self, h):
        return h + self.fn(h)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.RMSNorm(D, eps=1e-6)
        self.qkv = nn.Linear(D, 3 * D)
        self.merge = nn.Linear(D, D)
        self.merge.weight.data.mul_((2 * DEPTH) ** -0.5)
        nn.init.zeros_(self.merge.bias)
        self.ff = FF()
        self.freq = nn.Parameter(torch.randn(2, HEADS, FREQ) * 0.45)
        self.gamma = nn.Parameter(torch.zeros(HEADS, 1, 1))
        self.neighbor = nn.Parameter(torch.zeros(2, HEADS, 1, 2 * FREQ))

    def forward(self, h, price, index, inside, valid):
        q, k, v = (
            self.qkv(self.norm(h))
            .view(len(h), h.shape[1], 3, HEADS, -1)
            .permute(2, 0, 3, 1, 4)
        )
        angle = (
            index[None, :, None] * self.freq[0, :, None, :]
            + price[:, None, :, None] * self.freq[1, :, None, :]
        )
        co, si = angle.cos(), angle.sin()

        def rotate(x):
            a, b = x.chunk(2, -1)
            return torch.cat((co * a - si * b, si * a + co * b), -1)

        scores = (rotate(q) @ rotate(k).transpose(-1, -2)) / math.sqrt(2 * FREQ)
        # First hide invalid projections. No padding row is used as a key or a neighbor.
        live = valid[:, None, :, None]
        scores = scores.masked_fill(~(live & live.transpose(-2, -1)), 0.0)
        logits = scores + self.gamma * path(scores, inside)
        weights = torch.softmax(
            logits.masked_fill(~live.transpose(-2, -1), -torch.inf), -1
        )
        v = v * live
        zero = torch.zeros_like(v[:, :, :1])
        u = v + self.neighbor[0] * torch.cat([zero, v[:, :, :-1]], 2)
        u = u + self.neighbor[1] * torch.cat([v[:, :, 1:], zero], 2)
        return (
            self.ff(h + self.merge((weights @ u).transpose(1, 2).reshape_as(h)))
            * valid[..., None]
        )


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        i = torch.arange(N)
        self.register_buffer("time", (i - (N - 1)).float())
        self.register_buffer("last", (i == N - 1).float()[None, :, None])
        d = i[None, :] - i[:, None]
        self.register_buffer("inside", torch.stack((d > 0, d > 1)))
        self.start = nn.Sequential(nn.Linear(4, D), FF())
        self.end = nn.Parameter(torch.zeros(D))
        self.encoder = nn.ModuleList(Block() for _ in range(DEPTH))
        self.joint = Joint()
        self.reader = nn.ModuleList(Block() for _ in range(DEPTH))
        self.offset = nn.Parameter(torch.zeros(2, D))
        self.price = nn.Linear(D, 4)
        self.mode = "level"
        self.register_buffer("gap_axis", torch.zeros(D), persistent=False)

    def set_reference(self, mode):
        if mode not in ("level", "local", "dual") or self.mode != "level":
            raise ValueError("set the reference once on a fresh model")
        self.mode = mode
        if mode == "dual":
            self.gap_axis = nn.Parameter(self.gap_axis.clone())

    def groups(self):
        enc = [
            self.end,
            *self.start.parameters(),
            *self.encoder.parameters(),
            *self.joint.parameters(),
            *([self.gap_axis] if self.mode == "dual" else []),
        ]
        dec = [self.offset, *self.reader.parameters(), *self.price.parameters()]
        return enc, dec

    def hidden(self, x, valid):
        w = x.size(1)
        fields, extra = reference(x, valid, self.mode)
        first = self.start[0](fields)
        if self.mode == "dual":
            first = first + extra * self.gap_axis
        h = self.start[1](first + self.last[:, -w:] * self.end) * valid[..., None]
        for block in self.encoder:
            h = block(h, x[..., 3], self.time[-w:], self.inside[:, :w, :w], valid)
        return h

    def decode(self, c, mats, valid):
        w = valid.size(1)
        h = self.joint.unpack(c, mats)[:, -w:]
        h = (h + self.offset[0] + self.last[:, -w:] * self.offset[1]) * valid[..., None]
        for block in self.reader:
            y = self.price(h)
            h = block(
                h, y[..., 0] + y[..., 3], self.time[-w:], self.inside[:, :w, :w], valid
            )
        y = self.price(h)
        # First actual opening is the saved anchor.
        prior = torch.cat((torch.zeros_like(valid[:, :1]), valid[:, :-1]), 1)
        o = y[..., :1] * prior[..., None]
        return torch.cat((o, y[..., 1:] + o), -1) * valid[..., None]

    def record(self, q, lens, mats):
        x, valid, anchor, s = relative(q, lens)
        h = self.hidden(x, valid)
        c = self.joint.pack(h, mats)
        return torch.cat((lens.float()[:, None], anchor[:, None], s[:, None], c), 1)

    def recover(self, z, mats, w=N):
        valid = mask(z[:, 0], w)
        y = self.decode(z[:, 3:], mats, valid)
        return restore_quote(y, valid, z[:, 1], z[:, 2])


def mask(lens, w):
    return torch.arange(w - 1, -1, -1, device=lens.device)[None, :] < lens[:, None]


def relative(q, lens):
    # q FP64 absolute quotes, right aligned. Window statistic never sees padding.
    w = q.shape[1]
    valid = mask(lens, w)
    origin = q[torch.arange(len(q), device=q.device), w - lens, 0]
    log = 1e4 * torch.log(
        torch.where(valid[..., None], q, origin[:, None, None]) / origin[:, None, None]
    )
    gap = (log[:, 1:, 0] - log[:, :-1, 3]).abs() * valid[:, :-1]
    s = ((log[..., 1] - log[..., 2]).sum(-1) + gap.sum(-1)) / lens
    s = torch.where(s == 0, 1.0, s).float()
    return (log / s[:, None, None]).float(), valid, origin.float(), s


def restore_quote(y, valid, anchor, s):
    price = anchor[:, None, None].double() * torch.exp(
        y.double() * s[:, None, None] / 1e4
    )
    return price.masked_fill(~valid[..., None], torch.nan)


def reference(x, valid, mode):
    if mode not in ("level", "local", "dual"):
        raise ValueError(mode)
    opening = x[..., :1]
    prior = torch.roll(valid, 1, 1) & valid
    prior[:, 0] = False
    gap = torch.where(prior[..., None], opening - x[..., 3:].roll(1, 1), 0.0)
    shape = x[..., 1:] - opening
    return (
        torch.cat((gap if mode == "local" else opening, shape), -1),
        gap if mode == "dual" else torch.zeros_like(gap),
    )
