import json
import torch
from screen import ROOT, PLAN
from functions import generated, rng
from mechanism import CausalShear
from trials import views, audit_views


def check():
    torch.set_num_threads(1)
    torch.manual_seed(759)
    x = generated(rng(891),16,True).double()
    y = x.clone()
    y[:,256:] *= -2
    # Counts of neighboring pairs and complete triplets at the finest level only.
    coverage = {}
    for name in PLAN['modes']:
        net = CausalShear(name).double()
        actual = net.encode(x).reshape_as(x)
        assert torch.equal(actual[:,:256],net.encode(y).reshape_as(x)[:,:256])
        q = net.mix(torch.eye(4,dtype=torch.double))
        u = actual @ q.T
        inv = 2*u-net.shear(u)
        error = float((inv-x).abs().max())
        assert error < 1e-9
        # A unit perturbation in the preceding close. Count access in the first lag,
        # independent of fitted coefficients. All terms here use dimensionless units.
        r = torch.eye(512,dtype=torch.double)
        h = net.history(r)
        i = torch.arange(511)
        count = int((h[i,i+1,0]>.5).sum())
        assert count==(448 if name=='block' else 511)
        assert torch.count_nonzero(h[torch.arange(512),torch.arange(512)])==0
        triple = int((net.width[1]>=2).sum())
        assert triple==(384 if name=='block' else 510)
        coverage[name]=dict(pairs=count,triples=triple,inverse=error)
    for kind in ('order','repeat','duration','train'):
        audit_views(views(rng(753),128,kind))
    return coverage


def decide():
    folder=ROOT/'reports/20261222_cpu'
    result = {}
    for seed in PLAN['seeds']:
        rows = {(m,a): json.loads((folder/f'{m}-{a}-{seed}.json').read_text())
                for m in PLAN['modes'] for a in (0,1)}
        for name in ('inputs','initial','params'):
            assert len({r[name] for r in rows.values()})==1
        end = {id_:row[str(PLAN['steps'])] for id_,row in rows.items()}
        summary = {}
        for m in PLAN['modes']:
            a,b=end[m,0],end[m,1]
            pc={}
            for field in ('standard','stress','prefixes'):
                old,new=a[field],b[field]
                pc[field] = (new['joint']>=max(.99,old['joint']-.005) and
                             new['recall']>=max(.99,old['recall']-.005) and
                             new['fpr']<=min(.005,old['fpr']+.002) and
                             new['close']<=old['close']+.1)
            cases = {}
            for j,case in enumerate(('order','repeat','duration')):
                x,y = torch.tensor(a[case]['paired'])/2, torch.tensor(b[case]['paired'])/2
                assert torch.equal(x[:,2],y[:,2])
                boot = torch.randint(len(x),(2500,len(x)),generator=rng(700+j))
                diff = (y[:,:2]-x[:,:2])[boot].mean(1)
                lower = torch.quantile(diff,.005,dim=0)
                init = rows[m,1]['0'][case]['rates']
                ok = all(y[:,k].mean() >= .8 and lower[k]>.05 and y[:,k].mean() >= init[k]+.05
                         for k in (0,1))
                cases[case]=dict(lower=lower.tolist(),passed=bool(ok),fixed=float(y[:,2].mean()),
                                 match_smoothed=bool(y[:,0].mean()>=y[:,2].mean()-.02))
            summary[m]=dict(price=pc,cases=cases,
                             qualified=all(pc.values()) and all(v['passed'] and v['match_smoothed']
                                                                 for v in cases.values()))
        result[str(seed)] = summary
    verdict = {'by_seed':result, 'passed':all(v['open']['qualified'] for v in result.values())}
    print('Joint gate:',verdict['passed'])
    return verdict


if __name__=='__main__':
    import sys
    stage=sys.argv[1]
    assert stage in ('audit','decide')
    out = check() if stage=='audit' else decide()
    dest=ROOT/'reports/20261222_cpu'
    dest.mkdir(parents=True,exist_ok=True)
    with (dest/f'{stage}.json').open('x') as f:
        json.dump(out,f,indent=2)
