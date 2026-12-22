import sys
import json
import time
import hashlib
from pathlib import Path
import torch
from torch import nn
from functions import prefix, generated, rng, masses, history_loss, summary, tally, digest
from mechanism import CausalShear, cosgap, gaps, encode_saved, auxiliary
from trials import views, audit_views


ROOT = Path(__file__).resolve().parents[1]
PLAN = json.loads((ROOT / 'configs/plan.json').read_text())


def rank(g):
    return torch.where(g > 1e-6, 1., torch.where(g < -1e-6, 0., .5))


def fixed(view):
    # Same storage budget for a fixed smoothing control. Untrained price and shape comparator only.
    u = view[:,:,0]
    price = u[...,0].cumsum(-1)
    smooth = nn.functional.avg_pool1d(price.flatten(0,1)[:,None], 17, 1, 8)[:,0]
    return cosgap(smooth.reshape(len(view),3,512).half().float())


@torch.no_grad()
def evaluate(net, final):
    results = {}
    for j,mode in enumerate(('order','repeat','duration')):
        g = rng(86001+j)
        cases = []
        for _ in range(PLAN['tests']//32):
            v = views(g,32,mode)
            audit_views(v)
            full, effect = gaps(net[0],v)
            cases.append(torch.stack([full,effect,fixed(v)],1))
        b = torch.cat(cases)
        results[mode] = dict(rates=rank(b).mean(0).tolist(), margin=b.mean(0).tolist(),
                             ties=(b.abs()<=1.e-6).sum(0).tolist())
        if final:
            results[mode]['paired'] = (2*rank(b)).int().tolist()
    for stress in (False,True):
        x = generated(rng(100037+int(stress)),64,stress)
        t = torch.full((64,),512)
        z = encode_saved(net[0],x)
        p = net[1].decode(z,t)
        results['stress' if stress else 'standard'] = summary([tally(p,x,t)])
    if final:
        x = generated(rng(95091),8,True)
        t = torch.arange(1,513).repeat_interleave(8)
        true = prefix(x.repeat(512,1,1),t)
        stored = torch.cat([net[0].encode(a).half() for a in true.split(32)])
        read = torch.frombuffer(bytearray(stored.numpy().tobytes()),dtype=torch.float16).view(-1,2048)
        y = torch.cat([net[1].decode(a.float(),b) for a,b in zip(read.split(32),t.split(32))])
        results['prefixes'] = summary([tally(y,true,t)])
        # The same eight ordinary pressure episodes get advanced by one bar. Compare encoded
        # innovations for common bars far from both boundaries, not raw right-aligned coordinates.
        prev = net[0].encode(prefix(x,torch.full((8,),511))).reshape(8,512,4)[:,1:]
        curr = net[0].encode(x).reshape(8,512,4)[:,:-1]
        results['shift_max'] = float((prev-curr).abs().max())
        results['shift_mean'] = float((prev-curr).abs().mean())
    return results


def main(kind, joint, seed):
    torch.set_num_threads(1)
    assert seed in PLAN['seeds'] and kind in PLAN['modes'] and joint in (0,1)
    torch.manual_seed(seed)
    start = time.perf_counter()
    net = nn.ModuleList([CausalShear(kind), CausalShear(kind)])
    h = hashlib.sha256()
    run = dict(kind=kind,enabled=joint,seed=seed,initial=digest(net),
               params=sum(p.numel() for p in net.parameters()), curve={})
    opt = torch.optim.AdamW(net.parameters(),lr=.008,weight_decay=0)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,PLAN['steps'],eta_min=.00001)
    g1,g2 = rng(seed+9400),rng(seed+5400)
    for step in range(PLAN['steps']+1):
        if step in (0, PLAN['steps']):
            run[str(step)] = evaluate(net,step>0)
            print(kind,joint,seed,step,run[str(step)]['order']['rates'],flush=True)
        if step==PLAN['steps']:
            break
        t = torch.multinomial(masses()[1],12,True,generator=g1)+1
        x = prefix(generated(g1,len(t)),t)
        v = views(g2,4,'train')
        if step == 0:
            audit_views(v)
        for data in (t,x,v):
            h.update(data.numpy().tobytes())
        opt.zero_grad(set_to_none=True)
        price = history_loss(net[1].decode(encode_saved(net[0],x),t),x,t)
        regular, effect = gaps(net[0],v)
        extra = auxiliary(regular, .01) + auxiliary(effect,.0002)
        objective = price + .01*joint*extra
        objective.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.,error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step==0 or (step+1)%128==0:
            run["curve"][str(step+1)] = [float(z.detach()) for z in (price,extra)]
    run.update(inputs=h.hexdigest(),final=digest(net),seconds=time.perf_counter()-start)
    folder = ROOT/'reports/20261222_cpu'
    folder.mkdir(exist_ok=True,parents=True)
    with (folder/f'{kind}-{joint}-{seed}.json').open('x') as f:
        json.dump(run,f,allow_nan=False,separators=(',',':'))


if __name__=='__main__':
    main(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
