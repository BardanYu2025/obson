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


def encode_all(net,x,override=None):
    z=torch.cat([net.encode(chunk,override=override) for chunk in x.split(16)])
    return stored(z.reshape(len(x),512,4),'half').double()


def odds(net,x,override=None):
    vals=[]
    for part in x.split(32):
        _,q,k,_=net.maps(part,override)
        # Compute from the actual projected vectors, using double precision for the subtraction.
        score=-(q[:,-1:].double()-k.double()).square().sum(-1)/(2*q.size(-1)**.5)
        vals.append(torch.stack([score[:,0]-score[:,-1],score.softmax(1)[:,:256].sum(1)],1))
    vals=torch.cat(vals)
    diff=(vals[::2]-vals[1::2]).abs()
    return dict(median_abs_log_ratio=float(diff[:,0].median()),mean_abs_log_ratio=float(diff[:,0].mean()),
                mean_weight_past_half=float(vals[:,1].mean()),mean_past_half_change=float(diff[:,1].mean()))


def chronological(ends,at):
    # Oracle address allowed only for this full-price diagnostic.
    values=ends.gather(1,at.repeat_interleave(2)[:,None]+torch.arange(48))
    order=values.argmax(1)<values.argmin(1)
    return int((order[::2]&(~order[1::2])).sum())


def diagnostics(net,initial):
    cal,src=panel(192,6332,False)
    test,at=panel(384,6333,True)
    result=dict(fingerprint=hashlib.sha256(cal.numpy().tobytes()+test.numpy().tobytes()).hexdigest())
    local1,local2=[stored(x,'half').double() for x in (cal,test)]
    result['local']=score_pair(local1,local2,src,at)
    ar1,ar2=target(local1),target(local2)
    result['arithmetic']=score_pair(ar1,ar2,src,at)
    result['oracle_price_control']=chronological(ar2[...,0],at)
    for label,m,ov in [('initial',initial,None),('trained',net,None),
                       ('endpoints',net,'local'),('uniform',net,'uniform'),('bag',net,'bag')]:
        if label in ('endpoints','bag') and net.arm not in ('route','norm','shift'):
            continue
        if label=='uniform' and net.arm=='sum':
            continue
        code=encode_all(m,test,ov)
        result[label]=score_pair(encode_all(m,cal,ov),code,src,at)
        result[label]['last_equal']=int((code[::2,-1]==code[1::2,-1]).all(-1).sum())
        y=m.decode(code.float().flatten(1))
        result[label]['oracle_decoded']=chronological(y[...,0],at)
        if net.arm!='sum' and label!='uniform':
            result[label]['attention']=odds(m,test,ov)
    return result
