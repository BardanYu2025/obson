"""Exact replay, no hyperparameter or data change."""
import copy, hashlib, sys
import torch
from functions import rng, generated, digest
from model import Recall, price_loss, PLAN, save



def restore(seed):
    mode="row"
    torch.set_num_threads(1)
    key=f'{mode}-{seed}'
    ref=PLAN['replay'][key]
    torch.manual_seed(seed)
    net=Recall(mode)
    assert digest(net)==ref['init']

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
    return net.eval().requires_grad_(False)
