"""Two observed intervals, four coordinates each. No score supervision."""
import torch
from model import target, save, PLAN
from functions import generated, rng, digest
import hashlib
import numpy as np


def four(n,seed,far):
    """Independent closed excursions in four sign assignments. No later bar reveals a past sign."""
    g=rng(seed)
    base=generated(g,n)
    at=torch.randint(8,105,(n,),generator=g) if far else torch.randint(270,341,(n,),generator=g)
    pos=torch.stack((at,at+torch.randint(36,111,(n,),generator=g)),1)
    signs=torch.tensor([[1,1],[1,-1],[-1,1],[-1,-1]])
    x=base[:,None].expand(-1,4,-1,-1).clone()
    for j in range(n):
        for m,s in enumerate(pos[j].tolist()):
            t=torch.arange(25)
            top=int(torch.randint(6,19,(),generator=g))
            h=3+8*torch.rand((),generator=g)
            c=h*torch.minimum(t/top,(24-t)/(24-top))
            c[1:-1]+=torch.randn(23,generator=g)*.2
            c=(256*c).round()/256
            assert c.mean()>0 and c[0]==c[-1]==0
            x[j,:,s:s+24,0]=signs[:,m,None]*c.diff()
            x[j,:,s:s+24,1]=0
    return x.flatten(0,1),pos.repeat_interleave(4,0)


def summaries(z,pos):
    # Same 12 inputs to the linear read for all representations. No other variant needed.
    take=torch.arange(len(z))[:,None]
    pieces=[]
    for s in pos.T:
        seg=z[take,s[:,None]+torch.arange(24)]
        pieces.append(seg.mean(1)-z[take,s[:,None]-1].squeeze(1))
    return torch.cat([*pieces,z.mean(1)],-1)



def ordinary(n,seed):
    g=rng(seed)
    x=generated(g,n)
    # Two random, non-overlapping intervals. No construction or sign manipulation.
    pos=torch.stack([torch.randint(1,233,(n,),generator=g),
                     torch.randint(256,489,(n,),generator=g)],1)
    return x,pos


def freeze(z):
    buf=z.half().contiguous().numpy().tobytes()
    assert len(buf)==z.numel()*2
    return torch.frombuffer(bytearray(buf),dtype=torch.float16).view(z.shape).double()


def encode(m,x):
    return freeze(torch.cat([m.encode(p).view(len(p),512,4) for p in x.split(16)]))


def vote(y,expected,group):
    # One score per individual presentation. No training, tuning or grouping at inference.
    value=(y[:,:4]*y[:,4:8]).sum(1)
    ok=(value.sign()==expected)&(value!=0)
    all_ok=ok.view(-1,group).all(1)
    return dict(n=len(all_ok),ties=int((value==0).sum()),single=float(ok.double().mean()),
                correct=int(all_ok.sum()),wins=all_ok.int().tolist())


def test(net,initial,x,pos,group):
    oracle=summaries(target(x.double()),pos)
    label=(oracle[:,0]*oracle[:,4]).sign()
    assert (label!=0).all()
    if group==4:
        assert torch.equal(label,label.new_tensor([1,-1,-1,1]).repeat(len(x)//4))
    z=encode(net,x)
    local=freeze(x)
    direct=target(local)
    out=dict(fingerprint=hashlib.sha256(x.numpy().tobytes()+pos.numpy().tobytes()).hexdigest(),
             positive=int((label>0).sum()))
    for name,y in [('initial',encode(initial,x)),('trained',z),('local',local),('level',direct)]:
        out[name]=vote(summaries(y,pos),label,group)
    # Same stored words via exact binary rescaling of one column, undo before any price use.
    # A power of two is exact on these finite inputs. No retraining or modified release.
    out['scale']=[]
    for j in range(4):
        s=torch.ones(4,dtype=z.dtype)
        s[j]=16
        shifted=freeze(z*s)
        assert torch.equal(shifted/s,z)
        out['scale'].append(vote(summaries(shifted,pos),label,group)['correct'])
    u=summaries(direct,pos)
    out['close_rule']=vote(u*torch.eye(4,dtype=u.dtype)[0].repeat(3),label,group)['correct']
    return out


def evaluate(net,initial):
    return dict(four=test(net,initial,*four(384,46333,True),4),
                untouched=test(net,initial,*ordinary(2048,32678),1))
