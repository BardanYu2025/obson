"""Fixed artificial-only price reconstruction: same paths, optimizer, clips, terminal decision."""
import hashlib
import sys
import time
import torch
from functions import rng, generated, digest
from model import PLAN, Recall, price_loss, save
from testbed import paths,counts,totals,predict,packed
from model import ROOT,REPORT,ohlc,target
import json


def main(mode,seed):
    assert mode in ('mass','sum') and seed in PLAN['seeds']
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    started=time.perf_counter()
    net=Recall(mode)
    total=lambda m:sum(p.numel() for p in m.parameters())
    rec=dict(mode=mode,seed=seed,init=digest(net),parameters=total(net),
             reader=total(net.read),curve={})
    generator=rng(93000+seed)
    trace=hashlib.sha256()
    optim=torch.optim.AdamW(net.parameters(),lr=PLAN['lr'],weight_decay=0.)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(optim,PLAN['updates'],eta_min=PLAN['min_lr'])
    monitor=generated(rng(94828),8)
    for step in range(PLAN['updates']+1):
        if step:
            x=generated(generator,PLAN['batch'])
            trace.update(x.numpy().tobytes())
            optim.zero_grad(set_to_none=True)
            loss=price_loss(net(x),x)
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            if step==1:
                rec['active_parameters']=sum(p.numel() for p in net.parameters() if p.grad is not None)
                rec['initial_grad']={k:sum(float(p.grad.norm()) for p in m.parameters()
                                             if p.grad is not None) for k,m in net.named_children()}
            optim.step()
            sched.step()
        if step%256==0:
            with torch.no_grad():
                c=totals([counts(predict(net,monitor),monitor)])
            rec['curve'][step]=dict(mae=c['close'],joint=c['joint'],
                    loss=float(loss.detach()) if step else None,grad=float(norm) if step else None)
            print(mode,seed,step,round(c['close'],4),round(c['joint'],4),flush=True)
    rec.update(inputs=trace.hexdigest(),final=digest(net),updates=step,train_seconds=time.perf_counter()-started)
    tag=f'{mode}-{seed}'
    match=json.loads((ROOT/'configs/reference.json').read_text())[tag]
    for k in ('init','final','inputs','updates'):
        assert rec[k]==match[k],k
    with torch.no_grad():
        net.eval()
        pressure=paths()['stress']
        pre=generated(rng(78192),1,True)
        rec['stress']=analyze(net,[x for x in pressure.split(8)],match['tests']['stress'],mode)
        rec['prefix']=analyze(net,[pre[:,:i].contiguous() for i in range(1,513)],match['tests']['prefix'],mode)
        rec['once']=analyze(net,[pre],None,mode)
    save(tag,rec)
    print('replayed',tag,rec['stress']['cross'],rec['prefix']['cross'],flush=True)


def signs(c):
    d=c.diff(dim=1)
    a,b=d[:,:-1],d[:,1:]
    return ((a>.5)&(b<-.5)).long()-((a<-.5)&(b>.5)).long()


def cross(y,a,b):
    t=signs(y)
    left=signs(a)
    right=signs(b)
    positive=t!=0
    miss1=positive&(left!=t)
    miss2=positive&(right!=t)
    fp1=(~positive)&(left!=0)
    fp2=(~positive)&(right!=0)
    margin=torch.minimum(y.diff(dim=1)[:,:-1].abs(),y.diff(dim=1)[:,1:].abs())-.5
    out={}
    for label,f,g in [('miss',miss1,miss2),('false',fp1,fp2)]:
        out[label+'_added']=int((~f&g).sum())
        out[label+'_removed']=int((f&~g).sum())
        out[label+'_common']=int((f&g).sum())
    out['few_margin']=int((miss2 & (margin<=.1)).sum())
    out['few_all']=int((positive & (margin<=.1)).sum())
    out['hard_miss']=int((miss2 & (margin>.5)).sum())
    out['hard_all']=int((positive & (margin>.5)).sum())
    return out


def analyze(net,groups,ref,mode):
    scores={k:[] for k in ['float','saved']}
    if mode=='mass':
        scores['uniform']=[]
    differences=[]
    first=None
    for x in groups:
        z=net.encode(x)
        a=net.decode(z)
        b=net.decode(packed(z)[0])
        scores['float'].append(counts(a,x))
        scores['saved'].append(counts(b,x))
        if mode=='mass':
            # Set every score to zero, retaining the learned V, the count and all other parameters.
            # Use identical SDPA as the original, rather than changing summation precision.
            h=net.token(x)
            q=torch.zeros_like(net.query(h))
            k=torch.zeros_like(net.key(h))
            from model import consider
            m=consider(q,k,net.value(h),'mass')
            v=net.store(torch.cat((h,m),-1)).flatten(1)
            scores['uniform'].append(counts(net.decode(packed(v)[0]),x))
        truth=ohlc(target(x.double()))[...,3]
        f=ohlc(a)[...,3]
        g=ohlc(b)[...,3]
        differences.append(cross(truth,f,g))
        if first is None and x.size(1)==512:
            first=dict(true=truth[0].tolist(),fp32=f[0].tolist(),fp16=g[0].tolist())
    summary={k:totals(v) for k,v in scores.items()}
    if ref is not None:
        for k,val in ref.items():
            actual=summary['saved']['raw'][k]
            if k in ('close','wick','step'):
                assert abs(actual-val)<1.e-7, (k,actual,val)
            else:
                assert actual==val, (k,actual,val)
    d={k:sum(z[k] for z in differences) for k in differences[0]}
    for label in ('float','saved'):
        raw=summary[label]['raw']
        term='removed' if label=='float' else 'added'
        assert d['miss_common']+d['miss_'+term]==raw['turns']-raw['hits']
        assert d['false_common']+d['false_'+term]==raw['false']
    return dict(summary=summary,cross=d,first=first)


if __name__=='__main__':
    main(sys.argv[1],int(sys.argv[2]))
