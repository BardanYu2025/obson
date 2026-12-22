import json
import time
from pathlib import Path
import hashlib
import sys

import torch
from functions import prefix, history_loss, masses, rng, generated, digest
from questions import switched, price, probes, old_case, RANKS
from recall import Recall

BASE=Path(__file__).resolve().parents[1]
DEST=BASE/'reports/20261222_cpu'
PLAN=json.loads((BASE/'configs/plan.json').read_text())


def save(name,obj):
    string=json.dumps(obj,allow_nan=False,separators=(',',':'))
    DEST.mkdir(exist_ok=True,parents=True)
    with (DEST/f'{name}.json').open('x') as f:
        f.write(string+'\n')


@torch.no_grad()
def evaluate(model, final):
    return dict(price=price(model,final),switch=switched(model),tests=probes(model),old_case=old_case(model))


def main(arm,seed):
    assert arm in PLAN['arms'] and seed in PLAN['seeds']
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    net=Recall(arm).float()
    h=hashlib.sha256()
    start=time.perf_counter()
    out=dict(arm=arm,seed=seed,params=sum(p.numel() for p in net.parameters()),init=digest(net),
             before=evaluate(net,False),curve={})
    g=rng(seed+18122)
    optim=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=0)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(optim,PLAN['steps'],eta_min=.0001)
    t0=torch.full((9,),512)
    for step in range(1,PLAN['steps']+1):
        # Same paired draw of nine full windows and nine prefixes. Ranks balanced within update.
        t=torch.multinomial(masses()[1],9,True,generator=g)+1
        x=generated(g,len(t))
        u=prefix(x,t)
        k=torch.tensor(RANKS).repeat(3)[torch.randperm(9,generator=g)]
        for data in (t,x,k):
            h.update(data.numpy().tobytes())
        optim.zero_grad(set_to_none=True)
        z=net.encode(torch.cat((u,x)),torch.cat((t,t0))).half().float()
        exact=history_loss(net.recover(z[:9],t),u,t)
        short=z[9:,:max(RANKS)]*(torch.arange(max(RANKS))[None,:]<k[:,None])
        approx=net.recover(short,t0)
        d=approx-x
        local=d.square().sum(-1)/(4-(torch.arange(512)==0).float())
        limited=(local+d[...,0].cumsum(1).square()/512).mean()
        obj=exact+(0. if arm=='full' else .1)*limited
        obj.backward()
        grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        optim.step()
        sched.step()
        if step==1 or step%128==0:
            out['curve'][step]=[float(v.detach()) for v in (exact,limited,grad)]
            print(arm,seed,step,out['curve'][step],flush=True)
    out.update(after=evaluate(net,True),exposure=h.hexdigest(),end=digest(net),
               seconds=time.perf_counter()-start)
    save(f'{arm}-{seed}',out)


if __name__=='__main__':
    main(sys.argv[1],int(sys.argv[2]))
