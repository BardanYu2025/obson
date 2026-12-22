"""Prefix-only writer. No raw OHLC passed to the decoder."""
from pathlib import Path
import json

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
PLAN = json.loads((ROOT / "configs/plan.json").read_text())
REPORT = ROOT / "reports/20261222_cpu"


def save(name, value):
    payload = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    REPORT.mkdir(parents=True, exist_ok=True)
    with (REPORT / (name + ".json")).open('x') as stream:
        stream.write(payload + '\n')


class Width(nn.Module):
    def __init__(self):
        super().__init__()
        d, f = PLAN['width'], PLAN['hidden']
        self.ff = nn.Sequential(nn.Linear(d,f,bias=False),nn.SiLU(),nn.Linear(f,d,bias=False))

    def forward(self, x):
        return x + .1*self.ff(x)



class Mix(nn.Module):
    """A contribution from the observed prefix. No stored scores or raw inputs."""
    def __init__(self):
        super().__init__()
        self.q = nn.Linear(2, 8)
        self.k = nn.Linear(2, 8)
        self.v = nn.Linear(2, 8, bias=False)
        self.out = nn.Linear(8, 2, bias=False)

    def forward(self, x, style):
        v = self.v(x)
        if style == "mean":
            t = torch.arange(1, 1+x.size(1), dtype=x.dtype, device=x.device)
            ctx = v.cumsum(1) / t[None, :, None]
        else:
            assert style == "joint"
            q, k = (F.rms_norm(proj(x), (8,), eps=1e-6) for proj in (self.q, self.k))
            ctx = F.scaled_dot_product_attention(q[:,None], k[:,None], v[:,None],
                                                 is_causal=True)[:,0]
        return .1 * self.out(ctx)


def shear(s, mix, style, sign):
    a, b = s.chunk(2, -1)
    return torch.cat((a, b + sign * mix(a, style)), -1)


class Recall(nn.Module):
    def __init__(self, arm):
        super().__init__()
        assert arm in PLAN["arms"]
        self.arm = arm
        d, v = PLAN["width"], PLAN["value"]
        self.input = nn.Linear(4, d)
        self.local = Width()
        # Advance initialization exactly as in the archived row control.
        nn.Linear(d, 4)
        nn.Linear(d, 4)
        nn.Linear(d, 4, bias=False)
        torch.rand(2)
        self.value = nn.Linear(d, v, bias=False)
        self.store = nn.Linear(d+v, 4, bias=False)
        self.read = nn.Sequential(nn.Linear(4,d,bias=False), Width(), nn.Linear(d,4,bias=False))
        self.write_mix = Mix()
        self.read_mix = Mix()
        # Start at a cancelling pair but use two independent parameter sets thereafter.
        self.read_mix.load_state_dict(self.write_mix.state_dict())
        self.late_v = nn.Linear(4, v, bias=False)
        self.late_out = nn.Linear(v, d, bias=False)

    def encode(self, x, ablate=False, override=None):
        h = self.input(x)
        if self.arm == 'late' or ablate:
            m = h.new_zeros((*h.shape[:2], PLAN['value']))
        else:
            m = self.value(h-self.input.bias).cumsum(1)
        s = self.store(torch.cat((self.local(h),m), -1))
        style = self.arm if override is None else override
        if style in ('mean', 'joint'):
            s = shear(s, self.write_mix, style, 1)
        return s.flatten(1)

    def decode(self, z, override=None):
        s = z.unflatten(-1,(-1,4))
        style = self.arm if override is None else override
        if style == 'late':
            h = self.read[0](s) + self.late_out(self.late_v(s).cumsum(1))
            return self.read[2](self.read[1](h))
        if style in ('mean', 'joint', 'reader'):
            variant = 'mean' if style == 'mean' else 'joint'
            s = shear(s, self.read_mix, variant, -1)
        return self.read(s)

    def forward(self, x):
        return self.decode(self.encode(x).half().float())


def target(x):
    r, g, u, b = x.unbind(-1)
    return torch.stack((r.cumsum(1),r-g,u,b),-1)


def increments(y):
    # Backward differences are for the loss. No integration of network answers.
    c, body, u, b = y.unbind(-1)
    r = torch.cat((c[:,:1], c[:,1:]-c[:,:-1]),1)
    return torch.stack([r,r-body,u,b],-1)


def per_bar(y,x):
    residual = increments(y)-x
    return residual.square().mean(-1)+(y[...,0]-x[...,0].cumsum(1)).square()/512


def price_loss(y,x):
    return per_bar(y,x).mean()


def ohlc(y):
    c, body, u, b = y.double().unbind(-1)
    o = c-body
    return torch.stack((o,torch.maximum(o,c)+u.clamp_min(0),
                        torch.minimum(o,c)-b.clamp_min(0),c),-1)*4
