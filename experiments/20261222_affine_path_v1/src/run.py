"""Fixed artificial-only price reconstruction: same paths, optimizer, clips, terminal decision."""
import hashlib
import sys
import time
import torch
from functions import rng, generated, digest
from model import PLAN, Recall, price_loss, save
from testbed import counts,totals,predict
from model import norm,inputs
from probe import diagnostics
from testbed import detail
from codec import price_panels
import copy


def main(mode,kind,seed):
    assert mode in PLAN['arms'] and seed in PLAN['seeds']
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    started=time.perf_counter()
    net=Recall(mode,kind)
    initial=copy.deepcopy(net).eval()
    total=lambda m:sum(p.numel() for p in m.parameters())
    rec=dict(mode=mode,kind=kind,seed=seed,init=digest(net),parameters=total(net),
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
            grad_norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            if step==1:
                rec['active_parameters']=sum(p.numel() for p in net.parameters() if p.grad is not None)
                rec['initial_grad']={k:sum(float(p.grad.norm()) for p in m.parameters()
                                             if p.grad is not None) for k,m in net.named_children()}
            optim.step()
            sched.step()
        if step%384==0:
            with torch.no_grad():
                c=totals([counts(predict(net,monitor),monitor)])
            rec['curve'][step]=dict(mae=c['close'],joint=c['joint'],
                    loss=float(loss.detach()) if step else None,grad=float(grad_norm) if step else None)
            print(kind,mode,seed,step,round(c['close'],4),round(c['joint'],4),flush=True)
    rec.update(inputs=trace.hexdigest(),final=digest(net),updates=step,train_seconds=time.perf_counter()-started)

    with torch.no_grad():
        net.eval()
        rec['price']=price_panels(net)
        rec['events']=detail(net)
        rec['order']=diagnostics(net,initial)
        x=generated(rng(66954),64,True)
        rec['stress_without_history']=totals([counts(predict(net,x,True),x)])
        z=net.input(inputs(monitor,kind))
        u=norm(z)
        ux=norm(net.input(inputs(10*monitor,kind)))
        spread=(u-ux).norm(dim=-1)
        mat=torch.cat([net.input.weight,net.input.bias[:,None]],1).double()
        rec['input_audit']=dict(singular=torch.linalg.svdvals(mat).tolist(),
                      factor10_median_distance=float(spread.median()),
                      angle=net.angle.tolist(),move_norm=float(net.move.weight.norm()))
        if mode!='sum':
            from testbed import packed
            for variant in ('uniform','local','bag'):
                v=torch.cat([net.decode(packed(net.encode(xx,override=variant))[0])
                             for xx in x.split(8)])
                rec['stress_'+variant]=totals([counts(v,x)])
        assert digest(net)==rec['final']
    rec['seconds']=time.perf_counter()-started
    save(f'{kind}-{mode}-{seed}',rec)
    print('done',kind,mode,seed,round(rec['seconds'],2),flush=True)


if __name__=='__main__':
    main(sys.argv[1],sys.argv[2],int(sys.argv[3]))
