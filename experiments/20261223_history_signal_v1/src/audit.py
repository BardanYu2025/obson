"""Training-part arithmetic only. No fitting, weights or hidden label based eligibility."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from .market import REPORT, panel

K = 16
T = 0.25
B = 28 * 1440


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def ranks(x):
    # Midranks per row with no comparison to other prices or timestamps.
    def mid(a):
        _, inv, freq = np.unique(a, return_inverse=True, return_counts=True)
        return (freq.cumsum() - (freq + 1) / 2)[inv] / (len(a)-1) - .5
    return np.stack([mid(a) for a in x])


def past(t, sym, blocks):
    # Require non-overlap in all 735 bars. Whole question and bank in separate blocks.
    assert np.array_equal(t[:,0]//B,blocks)
    assert np.array_equal(t[:,-1]//B,blocks)
    minute = t[:,48] % 1440
    session = np.select([minute < 8*60,minute < 12*60,minute < 18*60], [0,1,2], 3)
    rows = []
    for q in range(len(t)):
        b = np.flatnonzero((sym == sym[q]) & (session == session[q]) &
                           (blocks < blocks[q]) & (t[:,-1] < t[q,0]-1440))
        if len(b) >= K:
            b = b[t[b,0].argsort()][-K:]
            assert (t[b[:-1],-1]<t[b[1:],0]).all()
            rows.append([q,*b])
    if not rows:
        raise ValueError("No queries with sixteen earlier candidates")
    a = np.asarray(rows)
    return a[:,0], a[:,1:]


def weights(v, q, bank, query=None):
    u = v if query is None else query
    logits = (u[q,None,:]*v[bank]).sum(2)/T
    w = np.exp(logits-logits.max(1,keepdims=True))
    return w/w.sum(1,keepdims=True)


def nuisance(c):
    changes = np.diff(c, axis=1)
    sigma = np.sqrt(np.mean(changes**2,1))
    drift = (c[:,-1]-c[:,0])/(np.sqrt(changes.shape[1])*np.maximum(sigma,1.e-8))
    return np.stack([np.log1p(sigma),drift,(changes==0).mean(1)],1)


def nuisance_weights(c,q,bank):
    a=nuisance(c)
    # Scale from only the past bank for this query.
    z=(a[q,None]-a[bank])/np.maximum(a[bank].std(1,keepdims=True),.05)
    w=np.exp(-.5*np.minimum(100.,(z*z).mean(2)))
    return w/w.sum(1,keepdims=True)


def last_price(x):
    return unit(ranks(x[:,-16:]))


def controls(x,q,bank):
    d=np.diff(x,axis=1)
    return dict(uniform=np.full(bank.shape,1/K),nuisance=nuisance_weights(x,q,bank),
                sorted=weights(unit(np.sort(d,axis=1)),q,bank),
                edge=weights(unit(ranks(x[:,:16])),q,bank),
                recent=weights(last_price(x),q,bank))


def pairwise(y,q,bank):
    a=y[bank]
    return (np.linalg.norm(a-y[q,None],axis=-1)/np.sqrt(y.shape[1]),
            np.linalg.norm(a[:,:,None]-a[:,None],axis=-1)/np.sqrt(y.shape[1]))


def score(w,d1,d2):
    return np.sum(w*d1,1)-.5*np.einsum("ij,ijk,ik->i",w,d2,w)


def bridge(x):
    return x-(x[:,:1]+(x[:,-1:]-x[:,:1])*np.linspace(0,1,x.shape[1]))


def shape64(x):
    return unit(bridge(x).reshape(len(x),64,8).mean(2))


def hidden(c,y,q,bank,seed):
    r=np.random.default_rng(seed)
    w=controls(c,q,bank)
    v=unit(ranks(c))
    w["ordered"]=weights(v,q,bank)
    w["scrambled"]=weights(unit(ranks(np.take_along_axis(c,r.random(c.shape).argsort(1),1))),q,bank)
    d1,d2=pairwise(y,q,bank)
    result={name:score(a,d1,d2) for name,a in w.items()}
    # Each permutation reassigns the weights within the very same historical bank.
    result["placebo"]=np.mean([
        score(np.take_along_axis(w["ordered"],r.random(bank.shape).argsort(1),1),d1,d2)
        for _ in range(16)],0)
    return result


def questions(c):
    # Untrained questions about a visible trajectory. Not hidden-past labels.
    b=bridge(c)
    hi,lo=c.argmax(1),c.argmin(1)
    return dict(
        extremes=(hi < lo).astype(float)+.5*(hi==lo),
        dwell=((b[:,1:-1]>0)+.5*(b[:,1:-1]==0)).mean(1),
        return_rate=(np.sign(np.diff(c,axis=1)[:,1:])*np.sign(np.diff(c,axis=1)[:,:-1])<0).mean(1)
    )


def intact(c,q,bank):
    w=controls(c,q,bank)
    w["rank"]=weights(unit(ranks(c)),q,bank)
    w["full_bridge"]=weights(unit(bridge(c)),q,bank)
    v=shape64(c)
    w["summary"]=weights(v,q,bank)
    # Only a fixed illustration. Perturb the query, never the historical targets.
    for seed in (371,372):
        r=np.random.default_rng(seed)
        noisy=unit(v+r.standard_normal(v.shape)/np.sqrt(64*3))
        w["noise"+str(seed)]=weights(v,q,bank,noisy)
    return {name:{mode:((a*y[bank]).sum(1)-y[q])**2 for mode,a in w.items()}
            for name,y in questions(c).items()}


def summarize(res,blocks):
    b,inv,freq=np.unique(blocks,return_inverse=True,return_counts=True)
    return {name:dict(mean=float(x.mean()),sums=np.bincount(inv,weights=x).tolist())
            for name,x in res.items()}


def gains(res,key,refs,blocks):
    main=res[key]
    ans={}
    _,inv=np.unique(blocks,return_inverse=True)
    for ref in refs:
        d=res[ref]-main
        bs=np.bincount(inv,weights=d)
        avg=res[ref].mean()
        ans[ref]=dict(relative=float(d.mean()/avg) if avg else 0.,
                      positive_blocks=int((bs>0).sum()),blocks=len(bs))
    return ans


def cleared(gain,floor):
    return all(row["relative"]>=floor and row["positive_blocks"]*5>=row["blocks"]*3
               for row in gain.values())


def audit(folder):
    prices,t,sym,blocks=panel(folder)
    q,bank=past(t,sym,blocks)
    b=blocks[q]
    keys,freq=np.unique(b,return_counts=True)
    eff=float(freq.sum()**2/(freq@freq))
    pr=len(np.unique(sym[q]))
    enough=bool(len(q)>=1000 and pr>=20 and eff>=16)
    out=dict(parents=len(t),queries=len(q),products=pr,blocks=keys.tolist(),
             counts=freq.tolist(),effective=eff,eligible=enough,
             digest=hashlib.sha256(np.column_stack([q,bank]).astype("<i8").tobytes()).hexdigest(),
             hidden={},intact={})
    y=ranks(prices[:,:32,3])
    for length in [152,512]:
        # No prefix scale, prefix ranks or boundary increments.
        c=prices[:,48:48+length,3].copy()
        data=hidden(c,y,q,bank,350+length)
        gain=gains(data,"ordered",set(data)-{"ordered"},b)
        out["hidden"][str(length)]=dict(scores=summarize(data,b),paired=gain,
                                        pass_gate=enough and cleared(gain,.002))
    out["hidden_full_ready"]=out["hidden"]["512"]["pass_gate"]
    out["hidden_both"]=all(row["pass_gate"] for row in out["hidden"].values())
    scores=intact(c,q,bank)
    for name,data in scores.items():
        refs=["uniform","nuisance","sorted","edge","recent"]
        gain={mode:gains(data,mode,refs,b) for mode in ["summary","noise371","noise372","full_bridge","rank"]}
        out["intact"][name]=dict(scores=summarize(data,b),paired=gain,
            noise_supported=enough and all(cleared(gain["noise"+str(seed)],.02) for seed in (371,372)))
    out["shape_only_screen"]=all(out["intact"][name]["noise_supported"] for name in ("extremes","dwell"))
    out["gpu"]=False
    return out


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("No optimized Python")
    result=audit(Path(sys.argv[1]))
    REPORT.mkdir(parents=True,exist_ok=True)
    with (REPORT/"audit.json").open("x") as f:
        json.dump(result,f,ensure_ascii=False,sort_keys=True,allow_nan=False,indent=2)
        f.write("\n")
    print({k:v for k,v in result.items() if k not in {"hidden","intact","blocks","counts"}})
