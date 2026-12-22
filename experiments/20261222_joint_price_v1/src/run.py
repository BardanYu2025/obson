"""Fixed artificial-only price reconstruction: same paths, optimizer, clips, terminal decision."""
import hashlib
import sys
import time
import torch
from functions import rng, generated, digest
from model import PLAN, Recall, price_loss, save
from testbed import counts,totals,predict
from probe import order,relation
from testbed import detail
from codec import price_panels
import copy
from codec import stored


def main(mode,seed):
    kind="parts"
    assert mode in PLAN['arms'] and seed in PLAN['seeds']
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    started=time.perf_counter()
    net=Recall(mode)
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
                rec['updated_elements']=sum(int(torch.count_nonzero(p.grad)) for p in net.parameters() if p.grad is not None)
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
        rec['order']=order(net,initial)
        rec['relation']=relation(net,initial)
        x=generated(rng(66954),64,True)
        ablated={}
        for case in ('no_reader','no_writer','neither','crossed','full'):
            ys=[]
            for block in x.split(8):
                z=net.encode(block,override='row' if case in ('no_writer','neither') else None)
                s=stored(z.view(len(block),-1,4),'feedback')
                if case=='crossed':
                    s=s.roll(1,0)
                ys.append(net.decode(s.flatten(1),override='row' if case in ('no_reader','neither') else None))
            ablated[case]=totals([counts(y,b) for y,b in zip(ys,x.split(8))])
        assert ablated['full']==rec['price']['stress']['feedback']
        rec['ablation']=ablated
        rec['casewise']=[]
        for block in x.split(8):
            s=stored(net.encode(block).view(len(block),-1,4),'feedback')
            y=net.decode(s.flatten(1))
            for xx,yy in zip(block,y):
                rec['casewise'].append(counts(yy[None],xx[None]))
        assert digest(net)==rec['final']
    rec['seconds']=time.perf_counter()-started
    save(f'{mode}-{seed}',rec)
    print('done',mode,seed,round(rec['seconds'],2),flush=True)


if __name__=='__main__':
    main(sys.argv[1],int(sys.argv[2]))
