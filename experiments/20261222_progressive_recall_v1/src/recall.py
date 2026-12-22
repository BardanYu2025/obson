"""One vector. Matched encoder and independent decoder for all ranks."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from functions import Hierarchy, local_fields


def cosine_basis():
    j = torch.arange(512, dtype=torch.float64)
    t = torch.cos((j[:, None]*math.pi/512)*(j+.5))/16
    t[0] /= math.sqrt(2)
    return t


class Look(nn.Module):
    """One attention query from the closing position, sent back to every valid site."""
    def __init__(self, width, price):
        super().__init__()
        self.price = price
        self.window = nn.Linear(12, width)
        self.key_value = nn.Linear(width, 2*width)
        self.query = nn.Linear(width, width)
        self.out = nn.Linear(width, 2, bias=False)
        with torch.no_grad():
            self.out.weight.mul_(.1)

    def forward(self, u, ok):
        # Five neighbouring observations, stride one. Future of the endpoint never visible.
        neigh = F.pad(u, (0,0,2,2)).unfold(1,5,1).flatten(2)
        if self.price:
            coord = u[:,:,0].cumsum(1)
        else:
            coord = u[:,:,0] - u[:,:,1]
        distance = torch.asinh(coord - coord[:, -1:])
        age = torch.arange(511, -1, -1, dtype=u.dtype, device=u.device)[None]/511
        features = torch.cat((neigh, distance[...,None], age.expand_as(distance)[...,None]), -1)
        h = F.silu(self.window(features))
        q = self.query(h[:, -1:])
        k, v = self.key_value(h).chunk(2, -1)
        s = (q*k).sum(-1, keepdim=True)/math.sqrt(q.shape[-1])
        w = s.masked_fill(~ok[...,None], -torch.inf).softmax(1)
        context = (w*v).sum(1,keepdim=True)
        update = self.out(F.silu(v+context) * (2*s.sigmoid()))
        return update.masked_fill(~ok[..., None], 0.)


class Layer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.first = Look(width,True)
        self.second = Look(width,False)

    def forward(self, x, ok, reverse=False):
        a,b = x.chunk(2,-1)
        if not reverse:
            b = b+self.first(a,ok)
            a = a+self.second(b,ok)
        else:
            a = a-self.second(b,ok)
            b = b-self.first(a,ok)
        return torch.cat((a,b),-1)


class Recall(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.fixed = arm=='fixed'
        width = 48 if arm=='wide' else 12
        self.write = Layer(width)
        self.read = Layer(width)
        self.register_buffer('basis', cosine_basis())

    def transform(self,x, transpose=False):
        b = self.basis.to(dtype=x.dtype)
        mat = b.T if transpose else b
        return (mat @ x.transpose(0,1).reshape(512,-1)).view(512,len(x),4).transpose(0,1)

    def encode(self,x,t):
        ok = Hierarchy.active(t,512)
        x = x.masked_fill(~ok[...,None],0.)
        y = self.write(x,ok)
        if self.fixed:
            y = x + 0*y
        return self.transform(y).reshape(len(x),2048)

    def recover(self,z,t,route='read'):
        # No hidden entries are available. z always contains consecutive complete frequency rows.
        freq = F.pad(z,(0,2048-z.shape[1])).reshape(-1,512,4)
        ok = Hierarchy.active(t,512)
        x = self.transform(freq,True).masked_fill(~ok[...,None],0.)
        if route=='read':
            x = self.read(x,ok,True)
        elif route=='inverse':
            if not self.fixed:
                x = self.write(x,ok,True)
        elif route!='cosine':
            raise ValueError(route)
        return local_fields(x,t)
