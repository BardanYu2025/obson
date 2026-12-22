"""Same learned states read two ways. Plus a parallel encoder identity check."""
import copy
import json
import sys
import torch
from inverse import inverse
from net import local_fields, levels, prefix
from replay import generated, rng, replay, tally, summary, ROOT


def packed(e, x, scale):
    """All right-aligned prefixes. No size-512 attention across the batch dimension."""
    b = len(x)
    n = 512
    slots = torch.arange(n)
    def children(span):
        return slots[:, None] + torch.arange(-7,1) * span
    x = e.fields(x)
    ids = children(1)
    child = x[:, ids.clamp_min(0)] * (ids>=0)[None,:,:,None]
    valid = (ids>=0).repeat(b,1)
    x = e.blocks[0](child.flatten(0,1), valid, scale).reshape(b,n,8,4)
    def merge(k, c):
        return e.time[k](c.transpose(-1,-2)).transpose(-1,-2).reshape(b,n,-1)
    x = merge(0, x)
    for k, span in [(1,8),(2,64)]:
        lanes = x.reshape(b,n//span,span,-1).transpose(1,2).flatten(0,1)
        data = e.blocks[k](lanes, torch.ones(lanes.shape[:2],dtype=torch.bool), scale)
        x = data.reshape(b,span,n//span,-1).transpose(1,2).reshape(b,n,-1)
        ids = children(span)
        x = merge(k, x[:,ids.clamp_min(0)] * (ids>=0)[None,:,:,None])
    return x


def both(net,z,t,scale):
    # The extra oracle gets encoder parameters, not an extra observation.
    return dict(learned=local_fields(net[1](z,t,scale), t),
                inverse=local_fields(inverse(net[0],z,t,scale==0.), t))


def edges(pred, x, t):
    y, real = levels(pred)*4., levels(x)*4.
    mask = torch.arange(512)[None,:] >= (512-t[:,None])
    err = (y-real).abs().amax(-1)
    return dict(above_half=int((mask & (err>.5)).sum()),
                above_one=int((mask & (err>1)).sum()), max=float(err.max()))


def sensitivity(net, scale, base):
    # Two distinct single-wick changes at each of 512 positions. Same close and opening.
    modified = base.expand(1024,-1,-1).clone()
    idx = torch.arange(1024)
    modified[idx, idx//2, 2+idx%2] += .25
    t = torch.full((32,),512)
    z0 = net[0](base.expand(32,-1,-1), t, scale).half().float()
    clean = both(net,z0,t,scale)
    all_scores = {'learned':[], 'inverse':[]}
    collisions = 0
    for start, panel in enumerate(modified.split(32)):
        z = net[0](panel,t,scale).half().float()
        collisions += int((z==z0).all(-1).sum())
        outs = both(net,z,t,scale)
        for k,pred in outs.items():
            change = (pred[...,2:].clamp_min(0)-clean[k][...,2:].clamp_min(0)).flatten(1) * 4
            rows = torch.arange(32)
            actual = start*32+rows
            same = change[rows,actual].clone()
            change[rows,actual] = 0
            spill = change.abs().amax(-1)
            all_scores[k].append(torch.stack((same,spill),1))
    result = dict(identical_states=collisions)
    for k, values in all_scores.items():
        same, spill = torch.cat(values).unbind(-1)
        ok = (same>spill) & ((same-1).abs()<=.1) & (spill<=.1)
        result[k] = dict(ok=int(ok.sum()), far=int(ok[:512].sum()),
                         worst_gain_error=float((same-1).abs().max()), worst_spill=float(spill.max()),
                         upper95_bp=float(same[188]), lower95_bp=float(same[189]))
    return result


@torch.no_grad()
def study(net, arm):
    scale = float(arm=='S')
    x = generated(rng(95091),8,True)
    paths = prefix(x.repeat(512,1,1), torch.arange(1,513).repeat_interleave(8))
    t = torch.arange(1,513).repeat_interleave(8)
    z = torch.cat([net[0](a,b,scale) for a,b in zip(paths.split(64), t.split(64))])
    zbytes = bytearray(z.half().numpy().tobytes())
    actual = torch.frombuffer(zbytes,dtype=torch.float16).view(-1,2048).float()
    assert len(zbytes) == 4096*4096
    panel = {}
    for precision, states in [('saved',actual),('before',z)]:
        pred = [both(net,a,b,scale) for a,b in zip(states.split(64),t.split(64))]
        for k in ('learned','inverse'):
            values = torch.cat([a[k] for a in pred])
            block = summary([tally(values,paths,t)])
            block['tail'] = edges(values,paths,t)
            panel[precision+'_'+k] = block
    # Check the batched alternative independently. No scores from this alternative.
    def compare(model, path, reference):
        emitted = packed(model, path, scale).transpose(0,1).reshape(-1,2048)
        return dict(max=float((emitted-reference).abs().max()),
                    different_halves=int((emitted.half()!=reference.half()).sum()))
    fast = compare(net[0],x,z)
    e = copy.deepcopy(net[0]).double()
    ix = torch.arange(0,len(t),8)
    explicit = torch.cat([e(a.double(),b,scale)
                          for a,b in zip(paths[ix].split(64),t[ix].split(64))])
    exact = compare(e,x[:1].double(),explicit)
    assert exact['max'] < 1.e-10
    return dict(prefixes=panel, interventions=sensitivity(net,scale,x[:1]),
                shortcut_fp64=exact, shortcut_fp32=fast)


if __name__=='__main__':
    arm, seed = sys.argv[1], int(sys.argv[2])
    tag = f'{arm}-{seed}'
    original = json.loads((ROOT/'configs/source.json').read_text())['identity'][tag]
    net, state = replay(seed,arm)
    assert all(original[k]==state[k] for k in ('stream','init','final'))
    result = dict(tag=tag, verified=state['final'], **study(net,arm))
    folder = ROOT/'reports/20261222_cpu'
    folder.mkdir(exist_ok=True,parents=True)
    with (folder/f'{tag}.json').open('x') as f:
        json.dump(result,f,allow_nan=False,indent=2)
    print(tag,result['interventions'],result['shortcut_fp64'],result['shortcut_fp32'])
