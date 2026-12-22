"""Fixed artificial-only price reconstruction: same paths, optimizer, clips, terminal decision."""
import hashlib
import sys
import time
import torch
from functions import rng, generated, digest
from model import PLAN, Recall, price_loss, save
from testbed import counts,totals,predict
from model import ROOT
from codec import price_panels
from search import probe
import copy
import json


def main(mode,seed):
    assert mode in ('mass','sum') and seed in PLAN['seeds']
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    started=time.perf_counter()
    net=Recall(mode)
    initial=copy.deepcopy(net).eval()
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
        rec['price'] = price_panels(net,match)
        rec['search'] = probe(net,initial)
        assert digest(net)==match['final'] and digest(initial)==match['init']
    rec['elapsed']=time.perf_counter()-started
    save(tag,rec)
    print('Replayed and audited',tag,rec['elapsed'],flush=True)


if __name__=='__main__':
    main(sys.argv[1],int(sys.argv[2]))
