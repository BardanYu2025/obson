"""Independent synthetic diagnostics. No gradient, one stored prefix per question."""
from functions import generated,rng
from model import target
from codec import stored
import torch
import numpy as np
import hashlib

def motif(g):
    def one(n, sign):
        # Independent magnitudes, asymmetric peaks. Each excursion closes exactly.
        x = generated(g, 1, length=n)[0]
        t = torch.arange(n+1)
        apex = int(torch.randint(n//3, 2*n//3+1, (), generator=g))
        amp = 3 + float(torch.rand((),generator=g))*8
        path = sign*amp*torch.minimum(t/apex,(n-t)/(n-apex))
        path[1:-1] += torch.randn(n-1,generator=g)*.35
        x[:,0] = (path*256).round().diff()/256
        assert x[:,0].sum() == 0
        return x
    n = int(torch.randint(14,35,(),generator=g))
    a,b = one(n,1),one(48-n,-1)
    c = generated(g,1,length=16)[0]
    return torch.stack([torch.cat([a,b,c]),torch.cat([b,a,c])])



def panel(n,seed,far):
    g=rng(seed)
    data=generated(g,n)
    pairs=data[:,None,:,:].expand(-1,2,-1,-1).clone()
    at=torch.randint(8,155,(n,),generator=g) if far else torch.randint(236,432,(n,),generator=g)
    for j,s in enumerate(at.tolist()):
        m=motif(g)
        pairs[j,:,s:s+64]=m
    return pairs.flatten(0,1),at


def signed_margin(x,coef):
    # One vote per mother. A tie has no information and gets half credit.
    raw=x@coef
    sign=raw.sign()
    return dict(count=len(raw),wins=int((sign==1).sum()),ties=int((sign==0).sum()),
                score=float((1+sign).double().mean()/2),votes=sign.int().tolist())


def read_modes(z,at):
    # Freeze a difference direction on calibration only. No information from test labels.
    aligned=z[torch.arange(len(z))[:,None],at.repeat_interleave(2)[:,None]+torch.arange(48)]
    views={'mean':z.mean(1),'last':z[:,-1],'addressed':aligned.flatten(1)}
    return {k:v[::2]-v[1::2] for k,v in views.items()}


def score_pair(cal,test,src,dst):
    a,b=read_modes(cal,src),read_modes(test,dst)
    return {k:signed_margin(b[k],a[k].mean(0)) for k in a}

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


def labels(z):
    return z.new_tensor([1,-1,-1,1]).repeat(len(z)//4)


def linear(cal,test):
    mu,scale=cal.mean(0),cal.std(0).clamp_min(1.e-8)
    x=(cal-mu)/scale
    b=torch.linalg.solve(x.T@x+torch.eye(x.shape[1],dtype=x.dtype),x.T@labels(x))
    score=((test-mu)/scale)@b
    correct=(score*labels(test)>0).reshape(-1,4)
    # Best possible separation by this fitted direction, granting a per-family threshold.
    d=(score.view(-1,4)[:,[0,3]].amin(1)-score.view(-1,4)[:,[1,2]].amax(1))
    return dict(single=float(correct.double().mean()),all4=int(correct.all(1).sum()),
                separable=int((d>0).sum()),wins=correct.all(1).int().tolist())


def rule(z,pos):
    # Explicitly programmed product of two price differences with known intervals.
    y=summaries(z,pos)
    ok=(y[:,0]*y[:,4]*labels(z)>0).view(-1,4)
    return int(ok.all(1).sum())


def raw(z):
    return stored(z,'half').double()


def fixed(y):
    # Pure arithmetic, no fitted parameters. A cumulative-mean shear of close into body.
    v=y.clone()
    v[...,1]+=y[...,0].cumsum(1)/torch.arange(1,1+y.size(1),dtype=y.dtype)
    return raw(v)


def project(m,x):
    return raw(torch.cat([m.encode(p).view(len(p),-1,4) for p in x.split(16)]))


def order(net,initial):
    a,p=panel(192,6332,False)
    b,q=panel(384,6333,True)
    result=dict(fingerprint=hashlib.sha256(a.numpy().tobytes()+b.numpy().tobytes()).hexdigest())
    for name,fn in [('local',raw),('level',lambda x: target(raw(x))),
                    ('shear',lambda x:fixed(target(x.double()))),
                    ('initial',lambda x:project(initial,x)),('trained',lambda x:project(net,x))]:
        result[name]=score_pair(fn(a),fn(b),p,q)
    return result


def relation(net,initial):
    a,p=four(192,46332,False)
    b,q=four(384,46333,True)
    result=dict(fingerprint=hashlib.sha256(a.numpy().tobytes()+b.numpy().tobytes()).hexdigest())
    for name,fn in [('local',raw),('level',lambda x:target(raw(x))),
                    ('shear',lambda x:fixed(target(x.double()))),
                    ('initial',lambda x:project(initial,x)),('trained',lambda x:project(net,x))]:
        za,zb=fn(a),fn(b)
        result[name]=linear(summaries(za,p),summaries(zb,q))
        if name=='level':
            result['rule_raw']=rule(zb,q)
        if name=='trained':
            decoded=torch.cat([net.decode(k.float().flatten(1)) for k in zb.split(16)]).double()
            result['rule_decoded']=rule(decoded,q)
    return result
