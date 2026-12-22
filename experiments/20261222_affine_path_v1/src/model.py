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


class Width(nn.Module):
    def __init__(self):
        super().__init__()
        d, f = PLAN['width'], PLAN['hidden']
        self.ff = nn.Sequential(nn.Linear(d,f,bias=False),nn.SiLU(),nn.Linear(f,d,bias=False))

    def forward(self, x):
        return x + .1*self.ff(x)



def inputs(x,kind):
    if kind == 'parts':
        return x
    assert kind=='bar'
    r,g,u,b=x.unbind(-1)
    return torch.stack([g,torch.maximum(g,r)+u,torch.minimum(g,r)-b,r],-1)


def norm(h):
    return F.rms_norm(h,(h.size(-1),),eps=1e-6)


def phases(x,angle):
    theta=-torch.arange(1,x.size(1)+1,device=x.device,dtype=x.dtype)[:,None]*angle
    return theta.cos(),theta.sin()


def rotate(z,phase):
    c,s=phase
    a,b=z[...,::2],z[...,1::2]
    return torch.stack([a*c-b*s,a*s+b*c],-1).flatten(-2)


def coordinates(q,k,u,angle,style):
    phase=phases(q,angle)
    if style=='bag':
        p=u.cumsum(1)
    elif style=='local':
        p=rotate(u,phase)
    elif style=='zero':
        p=torch.zeros_like(u)
    else:
        assert style=='affine'
        p=rotate(u,phase).cumsum(1)
    return rotate(q,phase)-p,rotate(k,phase)-p


def lift(q,k):
    # Drop the query-only offset. Restore the key norm, essential for Euclidean scores.
    return (torch.cat([q,torch.ones_like(q[...,:1])],-1),
            torch.cat([k,-.5*k.square().sum(-1,keepdim=True)],-1))


def attend(q,k,v):
    a,b=lift(q,k)
    return F.scaled_dot_product_attention(a[:,None],b[:,None],v[:,None],
                  is_causal=True,scale=q.size(-1)**-.5)[:,0]


class Recall(nn.Module):
    def __init__(self,arm,kind):
        super().__init__()
        assert arm in PLAN['arms'] and kind in PLAN['fields']
        self.arm,self.kind=arm,kind
        d,k,v=PLAN['width'],PLAN['key'],PLAN['value']
        self.input=nn.Linear(4,d)
        self.local=Width()
        self.query=nn.Linear(d,k)
        self.key=nn.Linear(d,k)
        self.move=nn.Linear(d,k,bias=False)
        self.angle=nn.Parameter(torch.rand(k//2)*torch.pi)
        self.value=nn.Linear(d,v,bias=False)
        self.store=nn.Linear(d+v,4,bias=False)
        self.read=nn.Sequential(nn.Linear(4,d,bias=False),Width(),nn.Linear(d,4,bias=False))

    def maps(self,x,override=None):
        x=inputs(x,self.kind)
        h=self.input(x)
        residual=h-self.input.bias
        normalized=norm(h)
        # Remove the response of the flat zero token under both value conventions.
        v=self.value(normalized-norm(self.input.bias) if self.arm=='norm' else residual)
        default='local' if self.arm in ('ends','endshift') else 'affine'
        q,k=coordinates(self.query(normalized),self.key(normalized),
                        self.move(residual),self.angle,override or default)
        return h,q,k,v

    def encode(self,x,ablate=False,override=None):
        h,q,k,v=self.maps(x,override if override in ('bag','local','zero') else None)
        if ablate:
            m=torch.zeros_like(v)
        elif self.arm=='sum' or override=='uniform':
            m=v.cumsum(1)
        else:
            a=attend(q,k,v)
            n=torch.arange(1,x.shape[1]+1,dtype=x.dtype,device=x.device)[None,:,None]
            if self.arm in ('shift','endshift'):
                s=v.cumsum(1)
                m=s+(a-s/n)
            else:
                m=a*n
        return self.store(torch.cat((self.local(h),m),-1)).flatten(1)

    def decode(self,z):
        return self.read(z.unflatten(-1,(-1,4)))

    def forward(self,x):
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
