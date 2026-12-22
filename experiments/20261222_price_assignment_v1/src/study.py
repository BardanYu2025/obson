"""Price-only study on generated paths. The frozen row network never sees market data."""
import hashlib
import sys
import time
import numpy as np
import torch
import baselines as base
from functions import generated,digest,rng
from model import target,ohlc,PLAN,save
from packet import Bank,neural,levels,coordinates,fit_map,transmit,reload,split_prices,decode_rows
from replay import restore
from testbed import paths,repeated,scenarios,track,counts,totals


def lattice(g,n,variant=False):
    x=generated(g,n)
    periods=8 if not variant else 13
    trend=(torch.rand(n,periods,generator=g)*3.5-1.5).exp2()
    pos=(torch.arange(512)[None]+torch.randint(0,64,(n,1),generator=g))*periods//512
    gain=trend.gather(1,pos%periods)
    tick=(torch.randint(0,5,(n,1),generator=g)-1).float().exp2()
    if variant:
        tick=tick*1.25
    def grid(a):
        return (a/tick).round()*tick
    gap=grid(18*torch.randn(n,512,generator=g)*(torch.rand(n,512,generator=g)<.007))
    gap[:,0]=0
    body=grid(4*(x[...,0]-x[...,1])*gain)
    return torch.stack((body+gap,gap,grid(4*x[...,2]*gain),grid(4*x[...,3]*gain)),-1)/4


def mixed(g):
    return torch.cat([generated(g,32),lattice(g,32)])


def log_hash(trace,x):
    trace.update(x.contiguous().numpy().tobytes())


def initial():
    return split_prices(torch.from_numpy(base.book()[:240])).clone()


def fit(net,seed,style):
    g=rng(seed+180100)
    torch.manual_seed(seed+6300)
    bank=Bank(style,initial())
    original=digest(bank)
    trace=hashlib.sha256()
    updates=0
    cal=mixed(g)
    log_hash(trace,cal)
    m=fit_map(*neural(net,cal))
    opt=torch.optim.AdamW([dict(params=[bank.words],lr=.055),
        dict(params=[p for k,p in bank.named_parameters() if k!='words'],lr=.006)],weight_decay=0)
    curve=[]
    for cycle in range(PLAN['cycles']):
        x=mixed(g)
        log_hash(trace,x)
        _,obs=neural(net,x)
        hist,s,q,k=bank.scan(observed=obs,examples=True)
        order=torch.randperm(len(s),generator=g)
        log_hash(trace,order)
        losses=[]
        for ix in order.split(2048):
            y=bank.gather(k[ix],bank.scale(hist[ix],s[ix]))
            loss=(q[ix]-y).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(bank.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                bank.words[:,2:].clamp_(min=0)
            losses.append(float(loss.detach()))
            updates+=1
        curve.append(dict(loss=float(np.mean(losses)),occupied=int(k.unique().numel()),
                          rate=float(bank.rate.weight.detach().norm()),norm=float(norm)))
        if (cycle+1)%8==0:
            print(style,seed,cycle+1,curve[-1],flush=True)
    assert digest(net)==PLAN['replay']['row-'+str(seed)]['final']
    return bank.eval(),m,dict(initial=original,training=trace.hexdigest(),steps=updates,
                        curve=curve,final=digest(bank),stem=digest(net),affine=m.tolist())


def award(x,y):
    d=base.totals(x,y)
    return dict(**base.combine(d),per_window={k:v.tolist() for k,v in d.items()})


def screens():
    return dict(regular=generated(rng(821045),192),changing=lattice(rng(821046),192,True))


def controls():
    panels={}
    for name,x in screens().items():
        p=ohlc(target(x.double())).numpy()
        stats={}
        for key in ('fixed','adaptive','close','candle','extrema'):
            y=base.bars(p,key) if key in ('candle','extrema') else base.recover(
                 base.quantize(p,key),len(p),512,key)
            stats[key]=award(p,y)
        panels[name]=stats
        for typ in ('adaptive','fixed'):
            bank=Bank('dictionary',initial()).eval()
            bank.policy='step'
            bank.unit=typ=='fixed'
            msg,_=bank.send(split_prices(torch.from_numpy(p).float()))
            pred=bank.receive(msg,len(x),512)
            stats[typ+'_step']=award(p,levels(pred).double().numpy())
    save('controls',panels)


def answer(net,bank,m,x):
    z,obs=neural(net,x)
    packets=transmit(bank,z,obs,m)
    view,restored=reload(bank,packets,m)
    y=torch.cat([decode_rows(net,b) for b in restored.split(16)])
    return y,levels(view).double().numpy(),packets


def report(net,bank,m):
    rec=dict(preview={},protect={},events={},untrained={})
    zero=Bank('dictionary',initial()).eval()
    for name,x in {**screens(),**paths()}.items():
        y,app,data=answer(net,bank,m,x)
        rec['protect'][name]=totals([counts(y,x)])
        if name in ('regular','changing'):
            true=ohlc(target(x.double())).numpy()
            rec['preview'][name]=award(true,app)
            zero.policy=bank.policy
            baseline=zero.send(neural(net,x)[1])[1]
            rec['untrained'][name]=award(true,levels(baseline).double().numpy())
            # A single stored prefix must admit an independent receiver.
            small,full=reload(bank,data[:1],m)
            diff=(levels(small).double()-torch.from_numpy(app[:1])).abs().max()
            err=(ohlc(decode_rows(net,full))-ohlc(y[:1])).abs().max()
            assert max(diff,err)<.01
            rec['preview'][name].update(batch_drift=[float(diff),float(err)],
                example=dict(actual=true[0].tolist(),preview=app[0].tolist(),full=ohlc(y[:1])[0].tolist()))
    x=repeated()
    y=answer(net,bank,m,x)[0]
    modified=scenarios(x)
    for name,u in modified.items():
        rec['events'][name]=track(y,answer(net,bank,m,u)[0],x,u)
    for t in (95,100,256,335):
        a,b=[answer(net,bank,m,v[:,:t])[0] for v in (x,modified['wick'])]
        dif=ohlc(b)-ohlc(a)
        dif[:,94,1]-=20
        rec['events'][str(t)]=dict(success=int((dif.abs().amax((1,2))<=2).sum()))
    # End every input at its own t, then pad AFTER the independent row writer.
    x=generated(rng(78192),1,True)
    y,_,data=answer(net,bank,m,x)
    summary=[]
    pieces=[neural(net,x[:,:t].contiguous()) for t in range(1,513)]
    z,obs=[torch.cat([torch.nn.functional.pad(pair[j],(0,0,0,511-i))
                      for i,pair in enumerate(pieces)]) for j in (0,1)]
    packets=transmit(bank,z,obs,m)
    _,again=reload(bank,packets,m)
    for t in range(1,513):
        summary.append(counts(decode_rows(net,again[t-1:t,:t].contiguous()),x[:,:t]))
    rec['protect']['prefix']=totals(summary)
    rec['prefix_drift']={}
    for t in [1,2,15,16,17,95,100,255,256,335,511,512]:
        a,_,subset=answer(net,bank,m,x[:,:t].contiguous())
        msg=data[0][:t]+data[0][512:512+7*t]
        _,cut=reload(bank,[msg],m)
        diff=(ohlc(a)-ohlc(y[:,:t])).abs().max()
        replay=(ohlc(decode_rows(net,cut))-ohlc(y[:,:t])).abs().max()
        rec['prefix_drift'][t]=dict(equal=bool(msg==subset[0]),recompute=float(diff),replay=float(replay))
    return rec


if __name__=='__main__':
    torch.set_num_threads(1)
    if sys.argv[1]=='controls':
        controls()
    else:
        start=time.time()
        style=sys.argv[1]
        seed=int(sys.argv[2])
        assert style in ('attention','dictionary') and seed in PLAN['seeds']
        net=restore(seed)
        bank,m,rec=fit(net,seed,style)
        key=style+'-'+str(seed)
        ref=PLAN['replay2'][key]
        assert all(rec[item]==expected for item,expected in ref.items())
        rec.update(style=style,seed=seed)
        with torch.no_grad():
            bank.policy='step'
            rec.update(report(net,bank,m))
            rec['alternatives']={}
            for mode,x in screens().items():
                q=ohlc(target(x.double())).numpy()
                _,obs=neural(net,x)
                panel={}
                for policy in ('original','price'):
                    bank.policy=policy
                    msg,_=bank.send(obs)
                    px=bank.receive(msg,len(x),512)
                    panel[policy]=award(q,levels(px).double().numpy())
                    if policy=='original':
                        assert panel[policy]['mae']==PLAN['prior'][key][mode]
                        panel['one_step']=bank.local
                rec['alternatives'][mode]=panel
            assert digest(bank)==rec['final']
        rec.update(total_seconds=time.time()-start)
        save(key,rec)
        print(key,round(time.time()-start,1),'done')
