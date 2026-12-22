"""Algebra, causal masking, gradient and order-collision checks, synthetic only."""
import torch
from functions import rng,generated,digest
from codec import emit,reload
from model import PLAN,inputs,price_loss,norm,Recall,save,coordinates,attend
from probe import panel


def brute(q,k,v,u,angle):
    # Directly compose k_j through the later bars without changing q_i's frame.
    stack=[]
    c,s=angle.cos(),angle.sin()
    replies=[]
    for i in range(q.size(1)):
        def move(z):
            a,b=z[...,::2],z[...,1::2]
            return torch.stack((c*a-s*b,s*a+c*b),-1).flatten(-2)+u[:,i]
        stack=[move(z) for z in stack]+[k[:,i]]
        sc=-(q[:,i:i+1]-torch.stack(stack,1)).square().sum(-1)/(2*q.size(-1)**.5)
        replies.append((sc.softmax(-1).unsqueeze(-1)*v[:,:i+1]).sum(1))
    return torch.stack(replies,1)


def algebra():
    torch.manual_seed(678)
    q,k,v,u=[torch.randn(2,13,d,dtype=torch.float64,requires_grad=True) for d in (4,4,8,4)]
    angle=torch.randn(2,dtype=torch.float64,requires_grad=True)
    cols=(q,k,v,u,angle)
    direct=brute(*cols)
    a,b=coordinates(q,k,u,angle,'affine')
    fast=attend(a,b,v)
    weights=torch.randn_like(fast)
    grad=lambda x:torch.autograd.grad((x*weights).sum(),cols)
    with torch.no_grad():
        diff=float((fast-direct).abs().max())
    gerr=max(float((f-g).abs().max()) for f,g in zip(grad(fast),grad(direct)))
    assert max(diff,gerr)<1e-10
    return dict(value=diff,gradient=gerr)


def main():
    torch.set_num_threads(1)
    audit=algebra()
    x=generated(rng(9926),3,length=97)
    raw=inputs(x.double(),'bar')
    o,h,l,c=raw.unbind(-1)
    back=torch.stack((c,o,h-torch.maximum(o,c),torch.minimum(o,c)-l),-1)
    torch.testing.assert_close(x.double(),back,rtol=0,atol=1e-12)
    pairs,pos=panel(16,3117,True)
    for n,addr in enumerate(pos.tolist()):
        a,b=pairs[2*n:2*n+2]
        assert torch.equal(a[:addr],b[:addr]) and torch.equal(a[addr+48:],b[addr+48:])
        assert sorted(a[addr:addr+48].tolist())==sorted(b[addr:addr+48].tolist())
        for sample,order in [(a,True),(b,False)]:
            segment=sample[addr:addr+48,0].cumsum(0)
            assert segment[-1]==0 and bool(segment.argmax()<segment.argmin())==order
    fingerprints=set()
    for arm in PLAN['arms']:
        for kind in PLAN['fields']:
            torch.manual_seed(PLAN['seeds'][0])
            net=Recall(arm,kind)
            fingerprints.add(digest(net))
            other=x.clone()
            other[:,39:]*=-2
            z=net.encode(x)
            assert torch.equal(z[:,:39*4],net.encode(other)[:,:39*4])
            assert z.shape==(3,4*97)
            for scheme in ('half','feedback'):
                p=emit(z[:1].reshape(1,-1,4).detach(),scheme)
                assert len(p)==97*8
                torch.testing.assert_close(reload(p[:39*8],scheme),reload(p,scheme)[:39],rtol=0,atol=0)
            loss=price_loss(net(x),x)
            loss.backward()
            expected=['input','value','local','store','read']
            if arm!='sum':
                expected+=['query','key','move']
                assert net.angle.grad.norm()>0
            for name in expected:
                assert sum(p.grad.norm() for p in getattr(net,name).parameters())>0
            assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
    assert len(fingerprints)==1
    # Pure scaling, with identical zero offset versus a learned offset.
    h=net.input(raw.float())
    zero=h-net.input.bias
    for label,y,w in [('no_bias',zero,10*zero),('affine',h,net.input(raw.float()*10))]:
        audit[label]=float((norm(y)-norm(w)).norm(dim=-1).median().detach())
    audit.update(arms=12,pairs=16,causal=True)
    save('audit',audit)
    print(audit,flush=True)


if __name__=='__main__':
    main()
