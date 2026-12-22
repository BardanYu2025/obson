"""Exact replay, no hyperparameter or data change."""
import copy, hashlib, sys
import torch
from functions import rng, generated, digest
from model import Recall, price_loss, PLAN, save
from geometry import evaluate


def main(mode,seed):
    torch.set_num_threads(1)
    key=f'{mode}-{seed}'
    ref=PLAN['replay'][key]
    torch.manual_seed(seed)
    net=Recall(mode)
    assert digest(net)==ref['init']
    initial=copy.deepcopy(net).eval()
    generator=rng(93000+seed)
    trace=hashlib.sha256()
    optim=torch.optim.AdamW(net.parameters(),lr=PLAN['lr'],weight_decay=0.)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(optim,PLAN['updates'],eta_min=PLAN['min_lr'])
    for step in range(PLAN['updates']+1):
        if step:
            x=generated(generator,PLAN['batch'])
            trace.update(x.numpy().tobytes())
            optim.zero_grad(set_to_none=True)
            loss=price_loss(net(x),x)
            loss.backward()
            grad_norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            optim.step()
            sched.step()
    assert trace.hexdigest()==ref['inputs']
    assert digest(net)==ref['final']
    with torch.no_grad():
        info=evaluate(net.eval(),initial)
    assert digest(net)==ref['final']
    save(key,dict(key=key,steps=step,verified=ref,results=info))
    print(key,'fingerprints OK',flush=True)


if __name__=="__main__":
    main(sys.argv[1],int(sys.argv[2]))
