"""Fixed-budget CPU experiment. Only generates synthetic prices. No weights are read."""
import hashlib
import json
import time
from pathlib import Path

import torch
from torch import nn

from net import Hierarchy, prefix, levels, local_fields, history_loss, masses

ROOT = Path(__file__).resolve().parents[1]
PLAN = json.loads((ROOT / "configs/plan.json").read_text())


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


def build(seed, arm):
    widths = PLAN["wide"] if arm == "W" else PLAN["widths"]
    sides = []
    for enc in (True, False):
        # Different initialization of the two sides. Same starting rotations for every arm.
        torch.manual_seed(seed * 53 + int(enc))
        sides.append(Hierarchy(widths, enc, enc or arm != "P"))
    return nn.ModuleList(sides)


def predict(net, x, t, scale, swap=False, no_read_blocks=False, fp16=True):
    z = net[0](x, t, scale)
    if fp16:
        z = z.to(torch.float16).float()
    if swap:
        z = z.roll(1, 0)
    return local_fields(net[1](z, t, 0 if no_read_blocks else scale), t)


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


def replay(seed, arm):
    torch.set_num_threads(1)
    start = time.perf_counter()
    net = build(seed, arm)
    scale = float(arm != 'L')
    rotation = [p for k, p in net.named_parameters() if k.endswith('.raw')]
    other = [p for k, p in net.named_parameters() if not k.endswith('.raw')]
    optim = torch.optim.AdamW([{'params': rotation, 'lr': .013},
                               {'params': other, 'lr': .0015}], weight_decay=0.)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(optim, PLAN['steps'], eta_min=.00001)
    gen = rng(40000 + seed)
    schedule = hashlib.sha256()
    data = dict(seed=seed, arm=arm, init=digest(net), rotation_init=digest(nn.ParameterList(rotation)),
                learned_parameters=sum(p.numel() for p in rotation + (other if scale else [])),
                checkpoints={}, histogram=[0]*512)
    active = torch.zeros(512, dtype=torch.long)
    for step in range(PLAN['steps'] + 1):
        if step == PLAN['steps']:
            break
        t = torch.multinomial(masses()[1], PLAN['batch'], replacement=True, generator=gen) + 1
        active += torch.bincount(t-1, minlength=512)
        x = prefix(generated(gen, len(t)), t)
        schedule.update(t.numpy().tobytes())
        schedule.update(x.numpy().tobytes())
        optim.zero_grad(set_to_none=True)
        y = predict(net, x, t, scale)
        loss = history_loss(y, x, t)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        if step == 0:
            data["first_norm"] = float(norm)
            data['grad_reached'] = sum(p.numel() for p in net.parameters() if p.grad is not None)
        optim.step()
        sch.step()
    data.update(histogram=active.tolist(), stream=schedule.hexdigest(), final=digest(net),
                seconds=time.perf_counter() - start)
    return net, data
