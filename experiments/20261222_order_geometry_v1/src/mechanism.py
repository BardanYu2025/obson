"""Three receptive fields on the same 512x4 causal additive coupling, no trained reader for matching."""
import torch
from torch import nn
from functions import Rotate, local_fields


class CausalShear(nn.Module):
    def __init__(self, kind):
        super().__init__()
        # Same basis and parameter allocation throughout. Only available lookback differs.
        self.kind = kind
        self.mix = Rotate(4)
        self.h = [1,2,3,4,5,6,7,15,31] + list(range(63,512,32))
        self.coeff = nn.Parameter(torch.randn(len(self.h),4)*.01)
        i = torch.arange(512)
        cap = {'block':i%8, 'rolling':i.clamp(max=7), 'open':i}[kind]
        width = torch.minimum(torch.tensor(self.h)[:,None],cap)
        self.register_buffer('width', width)
        self.register_buffer('left', (i-width).flatten())
        self.register_buffer('den', torch.tensor(self.h)[:,None].float().sqrt())

    def history(self, r):
        # c[i] is the sum of returns strictly before i. The masks put the prior first open at 0.
        c = torch.nn.functional.pad(r[:,:-1].cumsum(1), (1,0))
        acc = torch.nn.functional.pad(c[:,:-1].cumsum(1),(1,0))
        before = acc.index_select(1,self.left).reshape(len(c),-1,512)
        mean = (acc[:,None,:] - before) / self.width.clamp(min=1)
        return ((c[:,None,:]-mean)*(self.width>0)/self.den).transpose(1,2)

    def shear(self,x):
        a,b = x.chunk(2,-1)
        r = a[:,:,0]
        shift, gate = (self.history(r) @ self.coeff).chunk(2,-1)
        return torch.cat((a, b+shift+r[...,None]*gate),-1)

    def encode(self, x):
        return self.mix(self.shear(x)).flatten(1)

    def decode(self, z, lengths):
        return local_fields(self.shear(self.mix(z.reshape(-1,512,4))),lengths)


def encode_saved(model,x):
    return model.encode(x).half().float()


def cosgap(v):
    q, match, other = v.unbind(1)
    return torch.cosine_similarity(q,match,dim=-1) - torch.cosine_similarity(q,other,dim=-1)


def gaps(net, views):
    b = len(views)
    z = encode_saved(net,views.reshape(-1,512,4)).reshape(b,3,2,-1)
    d = z[:,:,0] - z[:,:,1]
    # Both observed prices use the identical historical background. No learned scoring head.
    return cosgap(z[:,:,0]), cosgap(d)


def auxiliary(gap, margin):
    return ((margin-gap).clamp_min(0)/margin).mean()
