from pathlib import Path
import hashlib
import json
import sys
import time
import torch
from functions import generated,rng,tally,summary,digest
from path import Memory
from pairs import test_set,train_pair,measure

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'reports/20261222_cpu'
CFG=json.loads((ROOT/'configs/plan.json').read_text())


def save(name,results):
    s=json.dumps(results,allow_nan=False,separators=(',',':'))
    REPORT.mkdir(parents=True,exist_ok=True)
    with (REPORT/f'{name}.json').open('x') as f:
        f.write(s+'\n')


def feature_loss(x,y):
    # Only first open fixed. Negative predictions of wick lengths incur error.
    diff=x-y
    rows=diff.square().sum(-1)
    weights=4-(torch.arange(x.size(1))==0).float()
    return (rows/weights+diff[...,0].cumsum(1).square()/512).mean()


def restore(z,reader,analytic=False):
    x=reader.recover(z,analytic)
    x[:,0,1]=0.
    return x


def training_loss(net,x):
    z=net.writer.write(x).half().float()
    return feature_loss(restore(z,net.reader),x)


@torch.no_grad()
def price(net):
    result={}
    for i,key in enumerate(('ordinary','stress')):
        x=generated(rng(66953+i),64,bool(i))
        t=torch.full((len(x),),512)
        z=torch.cat([net.writer.write(b).half() for b in x.split(8)])
        code=torch.frombuffer(bytearray(z.numpy().tobytes()),dtype=torch.float16).reshape(-1,512,4)
        pred=torch.cat([restore(c.float(),net.reader) for c in code.split(8)])
        ref=torch.cat([restore(c.float(),net.writer,True) for c in code.split(8)])
        result[key]=summary([tally(pred,x,t)])
        result[key+'_inverse']=summary([tally(ref,x,t)])
    # All operations are causal. Shorter prefixes have exactly the same mathematical answer.
    # Explicitly slice off the future in both directions for each of the 512 endpoints on one path.
    x=generated(rng(78192),1,True)
    stored=net.writer.write(x).half()
    predicted=restore(stored.float(),net.reader)
    t=torch.arange(1,513)
    j=torch.arange(512)[None,:]-512+t[:,None]
    mask=(j>=0)[:,:,None]
    rolled=mask*x[0,j.clamp_min(0)]
    pred=mask*predicted[0,j.clamp_min(0)]
    result['prefix_equivalent']=summary([tally(pred,rolled,t)])
    rows=[]
    max_drift=0.
    for i in range(1,513):
        a=x[:,:i]
        b=net.writer.write(a).half()
        restored=restore(b.float(),net.reader)
        max_drift=max(max_drift,float((restored-predicted[:,:i]).abs().max()))
        rows.append(torch.nn.functional.pad(restored,(0,0,512-i,0)))
    result['prefix_actual']=summary([tally(torch.cat(rows),rolled,t)])
    result['prefix_max_change']=max_drift
    return result


def exam(net,key,override=None):
    length,repeat,noise,num=CFG['cases'][key]
    x,y,size=test_set(length,repeat,noise,6972+repeat+length+int(noise),num)
    flat=x.flatten(0,1)
    pred=torch.cat([net.guess(chunk,True,override) for chunk in flat.split(32)])
    out=measure(pred,y,size)
    if key=='far' and override is None:
        # Hold the visible last lower wick exactly fixed *within* the entire intervention family.
        # Scores here only measure differences when one old upper wick is raised.
        visible=x.clone()
        visible[:,:,-1,3]=y[:,:1]
        p=torch.cat([net.guess(c) for c in visible.flatten(0,1).split(32)])
        out['visible_hit']=measure(p,y,size)['hit']
        # Independently replay fully observed sequences including their real varying last wick.
        visible[:,:,-1,3]=y
        step=[]
        for c in visible.flatten(0,1).split(16):
            stored=net.writer.write(c).half().float()
            last=net.writer.write(c,last=True).half().float()
            pred=restore(stored,net.reader)
            step.append(torch.stack(((pred[:,-1,3]-c[:,-1,3]).abs()*4,
                                     (last-stored[:,-1:]).abs().amax(dim=(1,2))),1))
        tests=torch.cat(step)
        out['observed_last_mae']=float(tests[:,0].mean())
        out['max_shortcut_drift']=float(tests[:,1].max())
    return out


@torch.no_grad()
def evaluate(net,arm,final):
    tests={k:exam(net,k) for k in (CFG['cases'] if final else ['short','far'])}
    if final and arm=='path':
        for mode in ('local','sum'):
            tests['intervention_'+mode]=exam(net,'far',mode)
    return tests


def run(arm,seed):
    assert arm in CFG['arms'] and seed in CFG['seeds']
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    start=time.perf_counter()
    model=Memory(arm)
    common=hashlib.sha256()
    for name,p in model.named_parameters():
        if not any(f'.{k}.' in name for k in ('extra','out','frame')):
            common.update(p.detach().numpy().tobytes())
    res=dict(arm=arm,seed=seed,init=digest(model),params=sum(p.numel() for p in model.parameters()),
             common=common.hexdigest(),zero=evaluate(model,arm,False),curve={})
    h=hashlib.sha256()
    g=rng(seed+4385)
    opt=torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=0)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,CFG['steps'],eta_min=.0001)
    for step in range(1,CFG['steps']+1):
        length=32 if step%3 else 64
        repeat=1+(step%2)
        raw=generated(g,8,length=length)
        masked,y,other=train_pair(g,32,length,repeat)
        for x in (raw,masked,y,other):
            h.update(x.numpy().tobytes())
        opt.zero_grad(set_to_none=True)
        replay=training_loss(model,raw)
        guess=model.guess(masked,stop=arm=='plain')
        correct=(guess-y).square().mean()
        swapped=(guess-other).square().mean()
        missing=(correct+swapped)*.5 if arm=='null' else correct
        obj=replay+.25*missing
        obj.backward()
        grad=torch.nn.utils.clip_grad_norm_([*model.writer.parameters(),*model.reader.parameters()],1.,error_if_nonfinite=True)
        torch.nn.utils.clip_grad_norm_(model.linear.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step==1 or step%128==0:
            res['curve'][step]=[float(v.detach()) for v in (replay,correct,swapped,grad)]
            print(arm,seed,step,res['curve'][step],flush=True)
    res.update(final=digest(model),inputs=h.hexdigest(),tests=evaluate(model,arm,True),
               price=price(model))
    res['seconds']=time.perf_counter()-start
    save(f'{arm}-{seed}',res)


if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]))
