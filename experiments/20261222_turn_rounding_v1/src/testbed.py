"""Only artificial history. Store FP16 and reload bytes before scoring."""
import hashlib
import torch
from functions import generated, rng
from model import ohlc, target, increments


def packed(z):
    a = z.detach().contiguous().half().cpu().numpy().tobytes()
    restored = torch.frombuffer(bytearray(a),dtype=torch.float16).view(z.shape).float()
    return restored, hashlib.sha256(a).hexdigest()


def predict(net,x,ablate=False):
    parts=[]
    for piece in x.split(8):
        z,_ = packed(net.encode(piece,ablate=ablate))
        parts.append(net.decode(z))
    return torch.cat(parts)


def counts(y,x):
    pred = ohlc(y)
    truth = ohlc(target(x.double()))
    diff = abs(pred-truth)
    success = diff.amax(-1)<=5
    gap = abs(x[...,1])*4>5
    def turns(p):
        d=p[...,3].diff(dim=1)
        return ((d[:,:-1]>.5)&(d[:,1:]<-.5)).long()-((d[:,:-1]<-.5)&(d[:,1:]>.5)).long()
    a,b = turns(truth),turns(pred)
    positive = a!=0
    step = (increments(y.double())[...,0]-x[...,0]).abs()*4
    wick = (y[...,2:].double().clamp_min(0)-x[...,2:]).abs().sum(-1)*2
    return dict(n=success.numel(),good=int(success.sum()),close=float(diff[...,3].sum()),
                early=success[:,:256].numel(),early_good=int(success[:,:256].sum()),
                gaps=int(gap.sum()),gap_good=int(success[gap].sum()),
                turns=int(positive.sum()),hits=int((a[positive]==b[positive]).sum()),
                neg=int((~positive).sum()),false=int((b[~positive]!=0).sum()),
                step=float(step.sum()),wick=float(wick.sum()),
                negative_wicks=int((y[...,2:]<0).sum()))


def totals(rows):
    t={k:sum(r[k] for r in rows) for k in rows[0]}
    ratio=lambda a,b='n': t[a]/t[b] if t[b] else None
    return dict(raw=t,joint=ratio('good'),close=ratio('close'),
                early=ratio('early_good','early'),jump=ratio('gap_good','gaps'),
                recall=ratio('hits','turns'),fpr=ratio('false','neg'),
                step=ratio('step'),wick=ratio('wick'))


def repeated():
    x=generated(rng(91121),64)
    # Recur twice with identical local prices and background that is nonzero elsewhere.
    x[:,320:352]=x[:,80:112]
    assert torch.equal(x[:,94],x[:,334])
    return x


def scenarios(x):
    # Signed step, two identical contexts, and an upper wick at a single source.
    bump=x.clone()
    bump[:,94,:2]+=5
    two=bump.clone()
    two[:,334,:2]-=5
    opposite=x.clone()
    opposite[:,94,:2]-=5
    opposite[:,334,:2]+=5
    assert torch.equal(two[:,94],opposite[:,334]) and torch.equal(two[:,334],opposite[:,94])
    wick=x.clone()
    wick[:,94,2]+=5
    return dict(step=bump,reverse=two,opposite=opposite,wick=wick)


def track(base,other,x,changed):
    dy=ohlc(other)-ohlc(base)
    goal=ohlc(target(changed.double()))-ohlc(target(x.double()))
    active=goal.abs()>10
    err=(dy-goal).abs()
    # Potential sub-micro changes in the binary representation of injected steps.
    assert (goal[~active].abs()<1e-4).all()
    peak=err.amax((1,2))
    hit=peak<=2.
    return dict(n=len(x),success=int(hit.sum()),rate=float(hit.double().mean()),
                max_error=peak.tolist(),on_mae=float(err[active].mean()),
                off_mae=float(err[~active].mean()),
                source_high=float(dy[:,94,1].mean()),copy_high=float(dy[:,334,1].mean()),
                end_close=float(dy[:,-1,3].mean()),middle_close=float(dy[:,255,3].mean()))


def detail(net):
    x=repeated()
    b=predict(net,x)
    modified=scenarios(x)
    result={k:track(b,predict(net,u),x,u) for k,u in modified.items()}
    # Physically truncate at several endpoints and query the same bar independently.
    for t in (95,100,256,335):
        base=predict(net,x[:,:t])
        w=predict(net,modified['wick'][:,:t])
        diff=ohlc(w)-ohlc(base)
        diff[:,94,1]-=20
        result[str(t)]=dict(pass_count=int((diff.abs().amax((1,2))<=2).sum()),
                            n=len(x),mean_wick_error=float(diff[:,94,1].abs().mean()))
    return result


def paths():
    x=generated(rng(98112),64,length=513)
    roll=x[:,1:].clone()
    roll[:,0,0]-=roll[:,0,1]
    roll[:,0,1]=0.
    return dict(ordinary=generated(rng(66953),64),stress=generated(rng(66954),64,True),
                shifted=roll,repeated=repeated())


def prefix_check(net):
    # All 512 endpoints, no data to the right of the actual close.
    x=generated(rng(78192),1,True)
    rows=[]
    reference=predict(net,x)
    max_drift=0.
    for t in range(1,513):
        current=x[:,:t].contiguous()
        stored,_=packed(net.encode(current))
        assert stored.numel()==4*t
        y=net.decode(stored)
        rows.append(counts(y,current))
        max_drift=max(max_drift,float((reference[:,:t]-y).abs().max())*4)
    return dict(**totals(rows),maximum_latent_readback_change_bp=max_drift)


@torch.no_grad()
def evaluate(net):
    result={}
    for name,x in paths().items():
        y=predict(net,x)
        result[name]=dict(**totals([counts(y,x)]),
                          per_path_close=[float(v) for v in (ohlc(y)-ohlc(target(x.double())))[...,3].abs().mean(1)])
        if name in ('ordinary','stress'):
            result[name+'_disabled']=totals([counts(predict(net,x,True),x)])
            result[name+'_swapped']=totals([counts(y.roll(1,0),x)])
            result[name+'_analytic']=totals([counts(target(packed(x)[0].double()),x)])
    result['prefix']=prefix_check(net)
    result['events']=detail(net)
    slope=torch.zeros(2,512,4)
    slope[0,:,0]=.25
    slope[1,:,0]=-.25
    s=predict(net,slope)
    result['constant_increment']=(s[:,[0,31,255,511],0]*4).tolist()
    return result
