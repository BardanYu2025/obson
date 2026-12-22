"""Independent analysis and synthesis transforms, for generated sequences only."""
import hashlib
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


class Hierarchy:
    @staticmethod
    def active(lengths, n):
        # Right-aligned prefix. The oldest partially filled group is visible.
        return (n - torch.arange(n, device=lengths.device) - 1) * (512 // n) < lengths[:, None]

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


def rng(seed):
    return torch.Generator().manual_seed(seed)


def generated(g, size, stress=False, length=512):
    def rand():
        return torch.rand((size, length), generator=g)
    def noise():
        return torch.randn((size, length), generator=g)
    # Unit = four log basis points. Independent innovations plus persistent and changing drifts.
    drift = torch.randn((size, (length+31)//32), generator=g).repeat_interleave(32, 1)[:, :length]
    scale = (.25 + rand() * 1.4)
    body = (.35 * drift + noise() * .8) * scale
    gap = noise() * (.04 + 1.7 * (rand() < .06))
    upper, lower = (noise().abs() * scale * .48 * (rand() > .25) for _ in range(2))
    if stress:
        body[:, :128] += .75
        body[:, 128:256] -= .75
        body[:, 256:320] *= .05
        gap[:, 64::121] += 5.
        gap[:, 127::121] -= 4.
        upper[:, 94::113] += 6.
        lower[:, 95::113] += 6.
    gap[:, 0] = 0
    return torch.stack((gap+body, gap, upper, lower), -1)


def digest(net):
    return hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in net.parameters())).hexdigest()


def tally(pred, truth, t):
    # Log bp; count every occurrence, evaluate separately from training weights.
    y, target = levels(pred) * 4, levels(truth) * 4
    mask = Hierarchy.active(t, 512)
    diff = (y - target).abs()
    hit = diff.amax(-1) <= 5.
    remote = mask & (torch.arange(512) < 256)
    def turns(c):
        changes = c[..., 3].diff(dim=1)
        return ((changes[:, :-1] > .5) & (changes[:, 1:] < -.5)).long() - (
            (changes[:, :-1] < -.5) & (changes[:, 1:] > .5)).long()
    true, guess = turns(target), turns(y)
    valid = mask[:, :-2]
    positive = valid & (true != 0)
    negative = valid & (true == 0)
    wick = (pred[..., 2:].clamp_min(0) - truth[..., 2:]).abs() * 4
    big_gap = (truth[..., 1].abs() * 4 > 5.) & mask
    return dict(bars=mask.sum(), success=(hit & mask).sum(), remote=remote.sum(),
                remote_success=(hit & remote).sum(), big_gap=big_gap.sum(),
                jump_success=(hit & big_gap).sum(), turns=positive.sum(),
                recovered=(positive & (true == guess)).sum(), negative=negative.sum(),
                false_turns=(negative & (guess != 0)).sum(),
                wick=wick[mask].double().sum()/2, close=diff[..., 3][mask].double().sum(),
                step=((pred[..., 0] - truth[..., 0]).abs()[mask] * 4).double().sum(),
                negative_wicks=(pred[..., 2:][mask] < 0).sum(),
                ends=diff[:, -1, 3].double().sum(), windows=len(pred))


def summary(counts):
    c = {k: sum(float(row[k]) for row in counts) for k in counts[0]}
    def ratio(k, total="bars"):
        return c[k] / c[total] if c[total] else None
    return dict(raw=c, joint=ratio("success"), remote=ratio("remote_success", "remote"),
                jumps=ratio("jump_success", "big_gap"), recall=ratio("recovered", "turns"),
                fpr=ratio("false_turns", "negative"), close=ratio("close"), step=ratio("step"),
                wick=ratio("wick"), end=ratio("ends", "windows"))
