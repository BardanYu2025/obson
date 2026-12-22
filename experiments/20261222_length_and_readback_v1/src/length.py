from pathlib import Path
import hashlib
import json
import sys
import time
import torch
from functions import generated,rng,tally,summary,digest
from path import Memory, conj, frames, mul, rope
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


def expand(x, repeat, random):
    """Insert empty bars only, retaining every nonempty candle in order."""
    n, length, _ = x.shape
    assert length in (32, 64)
    rows = torch.arange(n)[:, None]
    _, j = (x[:, :-1, 1] != 0).nonzero(as_tuple=True)
    j = j.view(n, 2 + 2 * repeat)
    pos = torch.rand(n, 512, generator=random)
    early = pos[:, 64:192].argsort(1)[:, :2].sort(1).values + 64
    later = pos[:, 192:-2].argsort(1)[:, :2 * repeat].sort(1).values + 192
    target = torch.cat([early, later], 1)
    out = x.new_zeros(n, 512, 4)
    out[rows, target] = x[rows, j]
    out[:, -1] = x[:, -1]
    assert torch.equal(out[out.any(-1)], x[x.any(-1)])
    return out


def usage(model, x):
    """Native last-query scores. No label, no access modification."""
    a = x[..., :3]
    f = model.writer.recall
    h = f.token(a)
    q, k, v = f.qkv(h).chunk(3, -1)
    u = conj(frames(f.frame(h), 'path'))
    q = torch.cat((mul(u, q[..., :4]), rope(q[..., 4:])), -1)
    k = torch.cat((mul(u, k[..., :4]), rope(k[..., 4:])), -1)
    scores = (q[:, -1:] * k).sum(-1) / (8 ** .5)
    prob = scores.softmax(-1)
    p = f.project((prob.unsqueeze(-1)*v).sum(1))
    assert torch.allclose(p, f(a, last=True)[:, 0], rtol=5e-5, atol=2e-5)
    source = (a[..., 1].abs() == 1)
    assert (source.sum(1) == 2).all()
    empty = (a == 0).all(-1)
    return scores, (prob * source).sum(-1), (prob * empty).sum(-1)


def compact(out):
    return {k: v for k, v in out.items() if k not in ('base', 'losses')}


@torch.no_grad()
def panels(model):
    result = {}
    for key, (length, repeat, noise, num) in CFG['cases'].items():
        x, y, size = test_set(length, repeat, noise, 6972+repeat+length+int(noise), num)
        flat = x.flatten(0, 1)
        out = measure(torch.cat([model.guess(c) for c in flat.split(32)]), y, size)
        result[key] = out
        if key in ('short', 'far'):
            measures = [usage(model,c) for c in flat.split(32)]
            out['source_mass'] = float(torch.cat([t[1] for t in measures]).mean())
            out['empty_mass'] = float(torch.cat([t[2] for t in measures]).mean())
            if key == 'short':
                # Prepending empty keys leaves the mathematical logits of all original keys intact.
                ext = torch.nn.functional.pad(flat, (0,0,480,0))
                pred = torch.cat([model.guess(c) for c in ext.split(32)])
                p = measure(pred, y, size)
                control = [usage(model,c) for c in ext.split(32)]
                p['source_mass'] = float(torch.cat([t[1] for t in control]).mean())
                p['empty_mass'] = float(torch.cat([t[2] for t in control]).mean())
                p['original_logit_drift'] = max(float((a[0]-b[0][:,480:]).abs().max())
                                                 for a,b in zip(measures,control))
                result['padded'] = p
    return result


def split_read(model, z, tie_mix, tie_attention):
    matrix = model.writer.rotation().T if tie_mix else model.reader.rotation()
    f = model.writer.recall if tie_attention else model.reader.recall
    a, b = (z @ matrix).split([3,1], -1)
    out = torch.cat([a, b + f(a)], -1)
    out[:,0,1] = 0.
    return out


@torch.no_grad()
def recoveries(model):
    result = {}
    for stress in (False, True):
        x = generated(rng(66953 + int(stress)), 64, stress)
        z = torch.cat([model.writer.write(c).half() for c in x.split(8)])
        # The same FP16 bytes are replayed by all four readers.
        code = torch.frombuffer(bytearray(z.numpy().tobytes()), dtype=torch.float16).view_as(z).float()
        block = dict(sha=hashlib.sha256(z.numpy().tobytes()).hexdigest())
        for mix, att, label in ((0,0,'learned'),(0,1,'attention'),(1,0,'matrix'),(1,1,'both')):
            pred = torch.cat([split_read(model,c,mix,att) for c in code.split(8)])
            data = summary([tally(pred,x,torch.full((len(x),),512))])
            data['lower_mae'] = float((pred[:,:,3]-x[:,:,3]).abs().double().mean()*4)
            if mix == att:
                expected = torch.cat([restore(c,model.writer if mix else model.reader,bool(mix))
                                      for c in code.split(8)])
                assert torch.equal(pred,expected)
            block[label] = data
        for a,b in [('learned','attention'),('matrix','both')]:
            assert block[a]['close'] == block[b]['close']
        result['stress' if stress else 'ordinary'] = block
    return result


def run(arm, seed):
    assert arm in CFG['modes'] and seed in CFG['seeds']
    expected = CFG['replay'][str(seed)]
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    start = time.perf_counter()
    model = Memory('path')
    first = digest(model)
    assert first == expected['init']
    h, seen = hashlib.sha256(), hashlib.sha256()
    g = rng(seed+4385)
    place = rng(seed+48197)
    opt = torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,CFG['steps'],eta_min=.0001)
    trace = {}
    for step in range(1,CFG['steps']+1):
        length=32 if step%3 else 64
        repeat=1+(step%2)
        raw=generated(g,8,length=length)
        masked,y,other=train_pair(g,32,length,repeat)
        for x in (raw,masked,y,other):
            h.update(x.numpy().tobytes())
        if arm == 'long':
            masked = expand(masked,repeat,place)
        seen.update(masked.numpy().tobytes())
        opt.zero_grad(set_to_none=True)
        replay=training_loss(model,raw)
        guess=model.guess(masked)
        correct=(guess-y).square().mean()
        obj=replay+.25*correct
        obj.backward()
        grad=torch.nn.utils.clip_grad_norm_([*model.writer.parameters(),*model.reader.parameters()],1.,error_if_nonfinite=True)
        torch.nn.utils.clip_grad_norm_(model.linear.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step == 1 or step % 256 == 0:
            trace[step] = dict(loss=[float(v.detach()) for v in (replay,correct,grad)])
            print(arm,seed,step,trace[step],flush=True)
    final = digest(model)
    assert h.hexdigest() == expected['inputs']
    if arm == 'replay':
        assert final == expected['final'], (final,expected['final'])
    result = dict(mode=arm,seed=seed,init=first,inputs=h.hexdigest(),actual_mask=seen.hexdigest(),
                  final=final,steps=step,trace=trace,tests=panels(model),price=recoveries(model))
    result['seconds'] = time.perf_counter()-start
    save(f'{arm}-{seed}',result)


if __name__ == '__main__':
    run(sys.argv[1],int(sys.argv[2]))
