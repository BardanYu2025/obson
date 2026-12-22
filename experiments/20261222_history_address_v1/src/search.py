"""Retrieval probes on counterfactual reorderings. All answers are in the past."""
import hashlib
import torch
from functions import generated, rng
from model import target
from codec import stored


def motif(g):
    def one(n, sign):
        # Independent magnitudes, asymmetric peaks. Each excursion closes exactly.
        x = generated(g, 1, length=n)[0]
        t = torch.arange(n+1)
        apex = int(torch.randint(n//3, 2*n//3+1, (), generator=g))
        amp = 3 + float(torch.rand((),generator=g))*8
        path = sign*amp*torch.minimum(t/apex,(n-t)/(n-apex))
        path[1:-1] += torch.randn(n-1,generator=g)*.35
        x[:,0] = (path*256).round().diff()/256
        assert x[:,0].sum() == 0
        return x
    n = int(torch.randint(14,35,(),generator=g))
    a,b = one(n,1),one(48-n,-1)
    c = generated(g,1,length=16)[0]
    return torch.stack([torch.cat([a,b,c]),torch.cat([b,a,c])])


def panel(size=256):
    g = rng(136027)
    xs, qs, inds, idx = [], [], [], []
    for _ in range(size):
        x = generated(g,1)[0]
        both = motif(g)
        ask = int(torch.randint(2,(),generator=g))
        qs.append(torch.stack([both[ask],motif(g)[ask]]))
        s = int(torch.randint(16,172,(),generator=g))
        t = int(torch.randint(260,437,(),generator=g))
        tag = int(torch.randint(2,(),generator=g))
        history = []
        for swap in (0,1):
            for reverse in (0,1):
                w = x.clone()
                w[s:s+64] = both[swap]
                w[t:t+64] = both[1-swap]
                w[s+64,2], w[t+64,2] = ((1.,4.) if tag == reverse else (4.,1.))
                history.append(w)
        xs.append(torch.stack(history))
        inds.append([s,t])
        idx.append([ask,ask,1-ask,1-ask])
    return torch.stack(xs),torch.stack(qs),torch.tensor(inds),torch.tensor(idx)


def scores(a, q, k):
    # Slide over all 448 possible ends that leave an answer in the stored prefix.
    # Never use the target address, a price tag or the candidate set for scoring.
    windows = a.double().unfold(1,k,1)[:,64-k:-1].transpose(-2,-1)
    template = q[:,-k:].double()
    assert windows.size(1) == 448
    if k > 1:
        windows = windows - windows.mean(-2,keepdim=True)
        template = template - template.mean(-2,keepdim=True)
    w = torch.nn.functional.normalize(windows.flatten(-2),dim=-1)
    e = torch.nn.functional.normalize(template.flatten(-2),dim=-1)
    return torch.bmm(w,e.unsqueeze(-1)).squeeze(-1)


def same(rows, starts, k):
    # Compare both candidate codes jointly, as bytes, at fixed addresses.
    ends = starts + 63
    ii = ends[:,:,None] + torch.arange(1-k,1)
    raw = rows.view(-1,4,512,4)
    data = raw[torch.arange(len(starts))[:,None,None,None],
               torch.arange(4)[None,:,None,None],ii[:,None,:,:]]
    bits = data.half().contiguous().view(torch.int16)
    assert torch.equal(bits.view(torch.float16).float(), data)
    return (bits[:,:2] == bits[:,2:]).flatten(1).all(1)


def measure(rows, q, starts, ix, save_examples=False):
    address = starts.repeat_interleave(4,dim=0)
    which = ix.flatten()
    answer = address.gather(1,which[:,None]).flatten()
    out = {}
    def store(k, test):
        out[k] = test.reshape(-1,4).all(1).int().tolist()
        out[k+'_single'] = int(test.sum())
    for k in (1,16,64):
        sc = scores(rows,q,k)
        ref = sc.gather(1,address)
        correct = ref.gather(1,which[:,None])
        other = ref.gather(1,1-which[:,None])
        store('choice'+str(k), (correct-other).flatten() > 1e-10)
    top = torch.topk(sc,2,dim=-1)
    guess = top.indices[:,0]
    unique = top.values[:,0] - top.values[:,1] > 1e-10
    exact = (answer == guess) & unique
    store('address',exact)
    store('within2',((answer-guess).abs()<=2) & unique)
    out['example'] = dict(start=(answer[:4]+1).tolist(),picked=(guess[:4]+1).tolist()) if save_examples else {}
    return out, guess, exact, answer


def representations(net, initial, x):
    local = stored(x,'half')
    yield 'local', local, local[:,:,2]*4
    y = target(local.double())
    yield 'arithmetic', y, y[:,:,2]*4
    init = initial.encode(x).view(len(x),-1,4)
    yield 'initial', stored(init,'half'), None
    z = net.encode(x).view(len(x),-1,4)
    for scheme in ('half','feedback'):
        rows = stored(z,scheme)
        prices = net.decode(rows.flatten(1))
        wick = prices[:,:,2].clamp_min(0)*4
        yield scheme,rows,wick
        if scheme == 'half':
            yield 'decoded',prices,wick


def probe(net, initial):
    panel_data = panel()
    report = {'inputs':hashlib.sha256(b''.join(t.numpy().tobytes() for t in panel_data)).hexdigest(),
              'collisions':{}, 'copy':{}, 'redraw':{}}
    for i in range(0,256,4):
        x,q,starts,ix = [t[i:i+4] for t in panel_data]
        x = x.flatten(0,1)
        hist = list(representations(net,initial,x))
        for name,rows,_ in hist:
            if name in ('local','initial','half'):
                col = report['collisions'].setdefault(name,{})
                for k in (1,16,64):
                    col[str(k)] = col.get(str(k),0) + int(same(rows,starts,k).sum())
        for qi,task in enumerate(('copy','redraw')):
            query = q[:,qi].repeat_interleave(4,0)
            cues = list(representations(net,initial,query))
            for (name,rows,wick),(other,cue,_) in zip(hist,cues,strict=True):
                assert name == other
                result,pick,hit,a = measure(rows,cue,starts,ix,i==0)
                if wick is not None:
                    ar = torch.arange(len(x))
                    truth = 4*x[ar,a+64,2]
                    recovered = wick[ar,pick+64]
                    accurate = (truth-recovered).abs()<=1
                    result['joint'] = (hit&accurate).view(-1,4).all(1).int().tolist()
                    result['joint_single'] = int((hit&accurate).sum())
                    if i==0:
                        result['example'].update(truth=truth[:4].tolist(),read=recovered[:4].tolist())
                dest = report[task].setdefault(name,{})
                for key,value in result.items():
                    if key=='example':
                        if value:
                            dest[key]=value
                    elif isinstance(value,list):
                        dest.setdefault(key,[]).extend(value)
                    else:
                        dest[key]=dest.get(key,0)+value
    return report
