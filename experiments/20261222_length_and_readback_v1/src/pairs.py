"""An artificial missing price. The encoder sees OHLC only, never any generator labels."""
import torch
from functions import rng,levels


def layout(g,n,length,repeat,noisy):
    # Fixed close through the old events. Ranges of old g distinguish roles but not the answer.
    stride=length//8
    pos=torch.rand(n,length,generator=g)
    sites=torch.cat([pos[:,stride:3*stride].argsort(1)[:,:2]+stride,
                     (pos[:,3*stride:-2].argsort(1)[:,:2*repeat]+3*stride).sort(1).values],1)
    x=torch.zeros(n,length,4)
    if noisy:
        x[:,:,1]=.04*torch.randn(n,length,generator=g)
        x[:,:,2:]=.04*torch.rand(n,length,2,generator=g)
    return x,sites


def plant(base,idx,u,v,first,query,repeat):
    x=base.clone()
    n=len(x)
    r=torch.arange(n)
    x[r[:,None],idx]=0
    x[r,idx[:,0],1]=1.
    x[r,idx[:,1],1]=-1.
    x[r,idx[:,0],2]=u
    x[r,idx[:,1],2]=v
    # Episodes appear in equal numbers, only their order changes. The price closes flat.
    x[r[:,None],idx[:,2:2+repeat],1]=2.*first[:,None]
    x[r[:,None],idx[:,2+repeat:],1]=-2.*first[:,None]
    x[:,-1]=0
    x[:,-1,0]=query*1.5
    # Lower wick is hidden before any upstream computation. It never changes C, H, previous prices.
    return x,torch.where((first*query)>0,u,v)


def train_pair(g,n,length,repeat):
    base,idx=layout(g,n,length,repeat,False)
    u,v=.25+1.5*torch.rand(2,n,generator=g)
    a,b=2*torch.randint(2,(2,n),generator=g)-1.
    x,y=plant(base,idx,u,v,a,b,repeat)
    return x,y,u+v-y


def test_set(length,repeat,noisy,seed,n):
    g=rng(seed)
    base,idx=layout(g,n,length,repeat,noisy)
    lo=.25+.5*torch.rand(n,generator=g)
    hi=1.25+.5*torch.rand(n,generator=g)
    cases=[]
    for f in (1.,-1.):
        for q in (1.,-1.):
            for u,v in ((lo,lo),(hi,lo),(lo,hi),(hi,hi)):
                x,y=plant(base,idx,u,v,torch.full((n,),f),torch.full((n,),q),repeat)
                cases.append((x,y))
    x=torch.stack([p[0] for p in cases],1)
    y=torch.stack([p[1] for p in cases],1)
    assert (x[:,:,-1,3]==0).all() and (x[:,:,-1,2]==0).all()
    assert torch.equal(x[:,:8,-1],x[:,8:,-1])
    # Same OHLC multiset, even including the small observation noise in the noise test.
    v=levels(x)
    assert torch.equal(v[:,:8].sort(2).values,v[:,8:].sort(2).values)
    # Outside the exchanged bars all four entries agree. Modified bars return to 0 and have no wick.
    changed=(x[:,:8]!=x[:,8:]).any(-1)
    assert (changed.sum(-1)==2*repeat).all()
    assert (x[:,:8][changed][:,[0,2,3]]==0).all()
    truth=y.reshape(n,4,4)
    assert torch.equal(truth[:,0,1],hi) and torch.equal(truth[:,1,1],lo)
    assert torch.equal(truth[:,2,1],lo) and torch.equal(truth[:,3,1],hi)
    return x,y,hi-lo


def measure(pred,y,size):
    n=len(size)
    p=pred.double().reshape(n,4,4)
    y=y.double().reshape(n,4,4)
    # Exact Bayes comparator among predictions blind to the order or to the last sign.
    err=(p-y).square().mean((1,2))
    blind=(y-y.mean(1,keepdim=True)).square().mean((1,2))
    assert torch.allclose(blind,size.double().square()/8,atol=1e-6)
    # Effects of raising only one old wick. Require both source switches under all query/order flips.
    effect=(p[:,:,1:3]-p[:,:,:1])/size[:,None,None].double()
    ref=torch.tensor([[1,0],[0,1],[0,1],[1,0]],dtype=torch.double)
    ok=((effect-ref).abs()<.25).all(-1).all(-1)
    return dict(error=float(err.mean()),blind=float(blind.mean()),relative=float(err.sum()/blind.sum()),
                correct=int(ok.sum()),n=n,hit=float(ok.double().mean()),
                mean_effect=effect.mean(0).tolist(),losses=err.tolist(),base=blind.tolist())
