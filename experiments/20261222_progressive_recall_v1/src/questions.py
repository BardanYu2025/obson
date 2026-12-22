import math
import torch
from functions import generated, prefix, levels, summary, rng, tally
from trials import views, audit_views

RANKS = [32,128,512]


def score(x, truth):
    d = x-truth
    bar = d.square().sum(-1)
    bar[:,0] *= 4/3
    trend = d[...,0].cumsum(1).square().mean(1)
    return torch.stack([.25*bar.mean(1)+trend/512, trend.sqrt()*4,
                        d[:,:,2:].abs().mean((1,2))*4],-1)


def path_basis():
    # Right singular vectors of cumulative sum, strongest first.
    j = torch.arange(512,dtype=torch.float64)
    phi = (2*j + 1)*math.pi/1025
    q = torch.cos(phi[:,None]*(j+.5))
    return q/q.norm(dim=1,keepdim=True)


def price_first(x, budgets=RANKS):
    # Mean-centered wick sizes are fixed at the generation-law expectation.
    q = path_basis().float()
    code = (x[...,0] @ q.T).half().float()
    rows=[]
    for k in budgets:
        out = torch.zeros_like(x)
        out[...,0] = code[:,:k] @ q[:k]
        out[...,2:] = math.sqrt(2/math.pi)*.95*.48*.75
        rows.append(score(out,x))
    return torch.stack(rows,1)


def frozen_scale(z):
    a,b,c = z.double().unbind(1)
    return torch.cosine_similarity(a,b,dim=-1) - torch.cosine_similarity(a,c,dim=-1)


def rate(gap):
    return float(.5+.5*((gap>1e-6).float().mean()-(gap< -1e-6).float().mean()))


def probes(net):
    out={}
    for j,mode in enumerate(('order','repeat','duration')):
        g=rng(89001+j)
        results=[]
        for _ in range(8):
            x=views(g,32,mode)
            audit_views(x)
            z=net.encode(x.reshape(-1,512,4),torch.full((192,),512)).half().float().reshape(32,3,2,-1)
            smooth=torch.nn.functional.avg_pool1d(
                x[:,:,0,: ,0].cumsum(-1).reshape(-1,1,512),17,1,8).reshape(32,3,512)
            results.append(torch.stack([frozen_scale(z[:,:,0]),frozen_scale(z[:,:,0]-z[:,:,1]),
                                         frozen_scale(smooth.half().float()),frozen_scale(z[:,:,0,:128])],-1))
        scores=torch.cat(results)
        out[mode]=dict(rates=[rate(v) for v in scores.T],ties=(scores.abs()<=1e-6).sum(0).tolist())
    return out


def switch_questions(seed,n):
    # H, H1, H2 x neutral, +, -. Two mirrored completions share the prior trajectory.
    # A full motif is 7 returns. The middle history edit reorders BOTH two-bar excursions.
    # The motif identifies an occurrence exactly. A following return moves the old price back to zero.
    g=rng(seed)
    amp=torch.randint(2,9,(n,1),generator=g)/4
    value=torch.randint(5,12,(n,),generator=g)/4
    # Variable sign, first site randomly either direction, never different in magnitude.
    sign=2*torch.randint(0,2,(n,),generator=g)-1
    orient=2*torch.randint(0,2,(n,1),generator=g)-1
    common=amp*orient*torch.tensor([.5,-.5,1.,-1.,-1.,1.])[None]
    edit=common.clone()
    edit[:,2:] *= -1
    site1=torch.randint(32,192,(n,),generator=g)
    site2=torch.randint(236,420,(n,),generator=g)
    r=torch.zeros(n,3,3,512)
    for h in range(3):
        for j,site in enumerate((site1,site2)):
            rows=torch.arange(n)
            for k in range(6):
                r[rows,h,:,site+k]=(edit if h==1+j else common)[:,k,None]
            r[rows,h,:,site+6]=(sign*value*(-1)**j)[:,None]
            r[rows,h,:,site+7]=(-sign*value*(-1)**j)[:,None]
    r[:,:,:,-7:-1]=common[:,None,None,:]
    r[:,:,1,-1]=value[:,None]
    r[:,:,2,-1]=-value[:,None]
    x=torch.zeros(n,3,3,512,4)
    x[...,0]=r
    x[...,2:]=.03125
    x[...,4,2:]=6.  # Hide both motifs from global extrema.
    # Mathematical positive control. Count matching complete return strings in the old history.
    a=r[:,:,:,:480].unfold(-1,7,1)
    found=(a==r[:,:,:,-7:].unsqueeze(-2)).all(-1).sum(-1)
    target=torch.where(sign==1,0,1)
    assert (found[:,0,1:]==1).all() and (found[:,:,0]==0).all()
    assert (found[torch.arange(n),1+target,1]==0).all()
    assert (found[torch.arange(n),2-target,2]==0).all()
    assert (found[:,1:,1:].sum(1)==1).all()
    # The perturbations keep the actual OHLC multiset and equal energy.
    v=levels(x)
    key=((v*32+256).long()*torch.tensor([1024**3,1024**2,1024,1])).sum(-1)
    assert (key.sort(-1).values==key[:,0:1].sort(-1).values).all()
    assert ((r[:,1:]-r[:,:1]).square().sum(-1).diff(dim=1)==0).all()
    return x, target


def switched(net):
    results=[]
    for j in range(16):
        x,winner=switch_questions(8810+j,16)
        z=net.encode(x.reshape(-1,512,4),torch.full((144,),512)).reshape(16,3,3,-1)
        both=[]
        for saved in (z.half().float(),z):
            cue=saved[:,:,1:]-saved[:,:,:1]
            d=(cue[:,1:]-cue[:,:1]).double().norm(dim=-1)
            sign=(1-2*winner)[:,None]*torch.tensor([1,-1])
            margin=sign*(d[:,0]-d[:,1])/(d.sum(1)+1e-10)
            both.append(torch.stack([((margin>.05).all(1) & (d.amax(1)>.005).all(1)).float(),margin.min(1).values,
                                      d.amax((1,2))],1))
        results.append(torch.stack(both,1))
    v=torch.cat(results)
    return dict(n=len(v),saved=v[:,0].mean(0).tolist(),unrounded=v[:,1].mean(0).tolist())


def price(net, full):
    result={}
    for label,seed,stress in [('ordinary',37501,False),('stress',37502,True)]:
        x=generated(rng(seed),128,stress)
        t=torch.full((len(x),),512)
        z=net.encode(x,t).half().float()
        cuts = torch.stack([score(net.recover(z[:,:k],t),x) for k in RANKS],1)
        fixed = net.transform(x).reshape(len(x),-1).half().float()
        plain = torch.stack([score(net.recover(fixed[:,:k],t,'cosine'),x) for k in RANKS],1)
        pieces={'learned':cuts,'cosine':plain,'path_first':price_first(x)}
        result[label]=dict(full=summary([tally(net.recover(z,t),x,t)]),
                           inverse=summary([tally(net.recover(z,t,'inverse'),x,t)]),
                           partial={k:a.mean(0).tolist() for k,a in pieces.items()})
        if full:
            result[label]['loss_samples']={k:a[:,:,0].tolist() for k,a in pieces.items()}
    if full:
        x=generated(rng(95091),8,True)
        t=torch.arange(1,513).repeat_interleave(8)
        truth=prefix(x.repeat(512,1,1),t)
        stored=torch.cat([net.encode(a,b).half() for a,b in zip(truth.split(32),t.split(32))])
        z=torch.frombuffer(bytearray(stored.numpy().tobytes()),dtype=torch.float16).view(-1,2048)
        for name in ['read','inverse']:
            rows=[]
            for a,b,c in zip(z.split(32),truth.split(32),t.split(32)):
                rows.append(tally(net.recover(a.float(),c,name),b,c))
            result['all_'+name]=summary(rows)
    return result


def old_case(net):
    # t394,404: opposite isolated log closes followed by returns to the origin.
    x=torch.zeros(2,2,512,4)
    x[:,:,510,2:]=4
    x[:,0,511,0]=1
    x[:,1,511,0]=-1
    x[0,:,393:395,0]=torch.tensor([1.,-1.])
    x[0,:,403:405,0]=torch.tensor([-1.,1.])
    x[1,:,:511,0]=-x[0,:,:511,0]
    z=net.encode(x.view(4,512,4), torch.full((4,),512)).reshape(2,2,-1)
    def norm(a):
        delta=a[:,0]-a[:,1]
        return (delta[0]-delta[1]).norm().item()
    return [norm(z.double()),norm(z.half().float().double())]
