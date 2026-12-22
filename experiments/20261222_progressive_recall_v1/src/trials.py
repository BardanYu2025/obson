"""Procedural pressure pairs. No market input."""
import torch
from functions import levels


def views(g,n,mode):
    # 384 interior slots. All three versions have the same final 64 bars.
    # Positive: non-overlapping echo of the same ordering. Negative: reorder two interior legs.
    k = {'train':8,'order':12,'repeat':12,'duration':12}[mode]
    step = 384//k
    rows = torch.arange(n)[:,None]
    seq = torch.ones(n,k)
    seq[:,k//2:] = -1
    seq = seq.gather(1,torch.rand(n,k,generator=g).argsort(1))
    if mode == 'repeat':
        # Same first/last orientation and same collection of excursions. Only ordering changes.
        p = torch.tensor([1,1,1,-1,-1,-1,1,1,1,-1,-1,-1.]).expand(n,-1)
        q = torch.tensor([1,-1,1,-1,1,-1,1,-1,1,-1,1,-1.]).expand(n,-1)
        choice = (torch.rand(n,1,generator=g)>.5)
        sign = 2*(torch.rand(n,1,generator=g)>.5).float()-1
        seq = torch.where(choice,p,q)*sign
        rival = torch.where(choice,q,p)*sign
    elif mode=='duration':
        # Same order. Redistribute lengths between like-signed episodes.
        seq = torch.tensor([1,1,-1,-1]*3).float().expand(n,-1) * (2*(torch.rand(n,1,generator=g)>.5).float()-1)
        rival = seq.clone()
    else:
        # Swap the two signs of four interior matched pairs, preserving endpoints.
        idx = torch.rand(n,k,generator=g)
        idx[:,0] = idx[:,-1] = -1
        up = idx.masked_fill(seq != 1,-2).topk(2,1).indices
        dn = idx.masked_fill(seq != -1,-2).topk(2,1).indices
        rival = seq.clone()
        rival.scatter_(1, up, -1)
        rival.scatter_(1, dn, 1)
    amp = torch.randint(2,9,(n,1),generator=g).float()/4
    # Relative positions deliberately jittered; the model never gets these indices.
    slots = 64+step*torch.arange(k)[None,:]+torch.randint(0,4,(n,k),generator=g)
    jitter = torch.randint(9,15,(n,k),generator=g)
    reverse = torch.rand(n,1,generator=g)<.5
    starts_a = slots + jitter*reverse
    starts_b = slots + jitter*(~reverse)
    widths = torch.randint(3,8,(n,1),generator=g).expand(-1,k)
    if mode=='duration':
        pattern = torch.tensor([3,7,3,7]*3).expand(n,-1)
        widths = torch.where(torch.rand(n,1,generator=g)<.5,pattern,10-pattern)
    rival_widths = (10-widths) if mode=='duration' else widths
    x = torch.zeros(n,3,2,512,4)
    x[...,2:] = .03125
    # Identical confirmed upper/lower extremes. Keep them outside the episodes.
    x[:,:,:,-2,2:] = 4
    x[:,:,0,-1,0] = 1.
    x[:,:,1,-1,0] = -1.
    for j,(s,v,w) in enumerate([(starts_a,seq,widths),(starts_b,seq,widths),
                                  (starts_b,rival,rival_widths)]):
        r = torch.zeros(n,512)
        r[rows,s] = v*amp
        r[rows,s+w] = -v*amp
        x[:,j,:,:-1,0] = r[:,None,:-1]
    return x


def audit_views(x):
    v = levels(x.reshape(-1,512,4)).reshape_as(x)
    # All one-bar OHLC multisets, entire range, temporal endpoints, true ranges and
    # conditional final bar match within a triplet. Exact binary prices in log-space.
    assert torch.equal(v[:,0,:,-64:],v[:,2,:,-64:])
    assert torch.equal(v[:,1,:,-64:],v[:,2,:,-64:])
    key = ((v*32+128).long()*torch.tensor([512**3,512**2,512,1])).sum(-1)
    keys = key.sort(-1).values
    assert (keys==keys[:,:1]).all()
    assert not (v[:,1]==v[:,2]).all()
    high = v[:,:,:,:,1].flip(-1).cummax(-1).values
    low = v[:,:,:,:,2].flip(-1).cummin(-1).values
    assert (high==high[:,:1]).all() and (low==low[:,:1]).all()
    # The gap of an orthogonal encoder under native cosine must be exactly zero before rounding.
    raw = x.double().flatten(-2)
    assert (raw.square().sum(-1)==raw.square().sum(-1)[:,:1]).all()
    assert ((raw[:,0]*(raw[:,1]-raw[:,2])).sum(-1)==0).all()
