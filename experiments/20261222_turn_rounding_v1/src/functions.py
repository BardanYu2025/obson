"""Generated price inputs, masks, weights and metrics."""
import hashlib
import torch


class Hierarchy:
    @staticmethod
    def active(lengths, n):
        # Right-aligned prefix. The oldest partially filled group is visible.
        return (n - torch.arange(n, device=lengths.device) - 1) * (512 // n) < lengths[:, None]

def levels(x):
    r, gap, u, l = x.unbind(-1)
    c = r.cumsum(-1)
    o = c - r + gap
    return torch.stack((o, torch.maximum(o, c) + u.clamp_min(0.),
                        torch.minimum(o, c) - l.clamp_min(0.), c), -1)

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
