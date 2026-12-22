"""Generated inputs only. One causal reversible write, no frequency sorting."""
import math
import torch
from torch import nn
from torch.nn import functional as F


def mul(a,b):
    # Hamilton product. The right factor acts first.
    w,x,y,z = a.unbind(-1)
    e,f,g,h = b.unbind(-1)
    return torch.stack((w*e-x*f-y*g-z*h, w*f+x*e+y*h-z*g,
                        w*g-x*h+y*e+z*f, w*h+x*g-y*f+z*e),-1)


def conj(x):
    return torch.cat((x[...,:1],-x[...,1:]),-1)


def scan(u):
    # Inclusive prefix products via binary tree. Works for non-powers of two.
    n=u.size(1)
    if n==1:
        return u
    half=n//2
    right=scan(mul(u[:,1::2],u[:,0:2*half:2]))
    mid=mul(u[:,2::2],right[:,:(n-1)//2])
    left=torch.cat((u[:,:1],mid),1)
    pairs=torch.stack((left[:,:half],right),2).flatten(1,2)
    return torch.cat((pairs,left[:,half:]),1)


def unit(a):
    return F.normalize(torch.cat((torch.ones_like(a[...,:1]),a),-1),dim=-1)


def frames(a,mode):
    u=unit(a)
    if mode=='path':
        return F.normalize(scan(u),dim=-1)
    if mode=='sum':
        # Accumulating the same per-step angles as vectors. Permuting steps keeps their sum.
        length=a.norm(dim=-1,keepdim=True)
        phase=(a*(length.atan()/length.clamp_min(1e-8))).cumsum(1)
        theta=phase.norm(dim=-1,keepdim=True)
        return torch.cat((theta.cos(),torch.sinc(theta/math.pi)*phase),-1)
    if mode=='local':
        return u
    raise ValueError(mode)


def rope(x):
    y=x.unflatten(-1,(-1,2))
    freq=10000.**(-torch.arange(y.shape[-2],dtype=x.dtype)/y.shape[-2])
    t=torch.arange(x.size(1),dtype=x.dtype)[:,None]*freq[None,:]
    a,b=y.unbind(-1)
    return torch.stack((a*t.cos()-b*t.sin(),a*t.sin()+b*t.cos()),-1).flatten(-2)


def attend(q,k,v,last=False):
    if last:
        q=q[:,-1:]
    return F.scaled_dot_product_attention(q[:,None],k[:,None],v[:,None],is_causal=not last)[:,0]


class ReadHistory(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.token=nn.Sequential(nn.Linear(3,24,bias=False),nn.SiLU(),nn.Linear(24,24,bias=False))
        self.qkv=nn.Linear(24,24)
        self.project=nn.Linear(8,1)
        if mode=='deep':
            self.extra=nn.Linear(24,24)
            self.out=nn.Linear(8,24)
        else:
            self.frame=nn.Linear(24,3,bias=False)
        with torch.no_grad():
            self.project.weight.mul_(.25)

    def forward(self,a,last=False,override=None):
        h=self.token(a)
        mode=self.mode if override is None else override
        if mode=='deep':
            q,k,v=self.extra(h).chunk(3,-1)
            h=h+self.out(attend(rope(q),rope(k),v))
        q,k,v=self.qkv(h).chunk(3,-1)
        # Half the key and query coordinates retain an ordinary bar clock.
        if mode=='deep':
            q,k=rope(q),rope(k)
        else:
            u=conj(frames(self.frame(h),mode))
            q=torch.cat((mul(u,q[...,:4]),rope(q[...,4:])),dim=-1)
            k=torch.cat((mul(u,k[...,:4]),rope(k[...,4:])),dim=-1)
        return self.project(attend(q,k,v,last))


class Coder(nn.Module):
    def __init__(self,mode):
        super().__init__()
        seed=int(torch.randint(1,2**31-1,()).item())
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.recall=ReadHistory(mode)
        self.mix=nn.Parameter(.12*torch.randn(4,4))

    def rotation(self):
        return torch.matrix_exp(self.mix-self.mix.T)

    def write(self,x,last=False,override=None):
        a,b=x[...,:3],x[...,3:]
        update=self.recall(a,last,override)
        if last:
            a,b=a[:,-1:],b[:,-1:]
        return torch.cat((a,b-update),-1)@self.rotation()

    def recover(self,z,analytic=False):
        rot=self.rotation()
        x=z@(rot.T if analytic else rot)
        a,b=x[...,:3],x[...,3:]
        return torch.cat((a,b+self.recall(a)),dim=-1)


class Memory(nn.Module):
    def __init__(self,arm):
        super().__init__()
        mode=arm if arm in ('local','deep','sum') else 'path'
        self.writer=Coder(mode)
        self.reader=Coder(mode)
        self.linear=nn.Linear(4,1)
        nn.init.constant_(self.linear.bias,1.)

    def guess(self,masked,last=True,override=None,stop=False):
        # Exactly the last four saved coordinates. No endpoint input, position or retrieved ID.
        z=self.writer.write(masked,last,override).half().float()
        return self.linear(z[:,-1].detach() if stop else z[:,-1]).squeeze(-1)
