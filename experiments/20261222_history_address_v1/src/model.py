"""Prefix-only writer. No raw OHLC passed to the independent address-wise readout."""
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


def ordinal(z):
    # Standard partial RoPE. Keep one pair unrotated to permit a constant key.
    pos = torch.arange(z.shape[1], device=z.device, dtype=z.dtype)
    c, s = pos.cos(), pos.sin()
    a, b = z[..., 2], z[..., 3]
    return torch.cat([z[..., :2], (a*c-b*s)[..., None], (a*s+b*c)[..., None]], -1)


def consider(q, k, v, mode):
    if mode == 'point':
        return v
    if mode == 'sum':
        return v.cumsum(1)
    if mode in ('soft','mass'):
        attended = F.scaled_dot_product_attention(q[:,None], k[:,None], v[:,None],
                    scale=1/PLAN['temperature'], is_causal=True)[:,0]
        if mode == 'mass':
            n = torch.arange(1,q.size(1)+1,device=q.device,dtype=q.dtype)
            return attended*n[None,:,None]
        return attended
    kv = (k.unsqueeze(-1)*v.unsqueeze(-2)).cumsum(1)
    if mode == 'ridge':
        kk = (k.unsqueeze(-1)*k.unsqueeze(-2)).cumsum(1)
        gram = kk + PLAN['penalty']*torch.eye(k.size(-1),device=k.device,dtype=k.dtype)
        q = torch.linalg.solve(gram, q.unsqueeze(-1)).squeeze(-1)
    elif mode == 'linear':
        q = q / PLAN['temperature']
    else:
        raise ValueError(mode)
    return (kv*q.unsqueeze(-1)).sum(-2)


class Width(nn.Module):
    def __init__(self):
        super().__init__()
        d, f = PLAN['width'], PLAN['hidden']
        self.ff = nn.Sequential(nn.Linear(d,f,bias=False),nn.SiLU(),nn.Linear(f,d,bias=False))

    def forward(self, x):
        return x + .1*self.ff(x)


class Recall(nn.Module):
    def __init__(self, arm):
        super().__init__()
        assert arm in PLAN['arms']
        self.arm = arm
        d, k, v = PLAN['width'], PLAN['key'], PLAN['value']
        self.token = nn.Sequential(nn.Linear(4,d,bias=False),Width())
        self.key = nn.Linear(d,k)
        self.query = nn.Linear(d,k)
        self.value = nn.Linear(d,v,bias=False)
        self.store = nn.Linear(d+v,4,bias=False)
        self.read = nn.Sequential(nn.Linear(4,d,bias=False),Width(),nn.Linear(d,4,bias=False))

    def encode(self, x, ablate=False):
        h = self.token(x)
        v = self.value(h)
        if ablate:
            m = torch.zeros_like(v)
        else:
            m = consider(ordinal(self.query(h)),ordinal(self.key(h)),v,self.arm)
        # Every prefix is self-contained. Never present the writer features to read().
        return self.store(torch.cat((h,m),-1)).flatten(1)

    def decode(self, z):
        return self.read(z.unflatten(-1,(-1,4)))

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
