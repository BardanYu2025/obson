import json
import sys
import torch
from functions import generated,rng,prefix,masses,history_loss
from questions import path_basis,switch_questions,old_case,RANKS
from screen import PLAN, DEST, save
from recall import Recall


def audit():
    t=torch.tensor([1,2,8,9,17,96,127,256,411,511,512])
    g=rng(9123)
    x=generated(g,len(t),True)
    u=prefix(x,t)
    moved=x.clone()
    moved[torch.arange(512)[None]>=t[:,None]]+=3.
    assert torch.equal(u,prefix(moved,t))
    l=torch.ones(512,512,dtype=torch.double).tril()
    q=path_basis()
    eye=torch.eye(512,dtype=torch.double)
    diag=q@(l.T@l)@q.T
    assert torch.allclose(q@q.T,eye,atol=1e-10,rtol=0)
    assert (diag-diag.diag().diag()).abs().max()<1e-7 and (diag.diag().diff()<0).all()
    w,p=masses()
    assert abs(float(p.sum())-1)<1e-12
    assert torch.allclose(w*torch.arange(512,0,-1),torch.ones_like(w)/512)
    for i in range(16):
        switch_questions(8810+i,16)
    results={}
    for arm in PLAN['arms']:
        torch.manual_seed(231)
        m=Recall(arm).double()
        v=m.encode(u.double(),t)
        error=(m.recover(v,t,'inverse')-u.double()).abs().max().item()
        assert error < 1e-9
        mask=torch.arange(512)[None]<(512-t[:,None])
        assert torch.equal(v,m.encode(u.double()+mask[...,None]*4.,t))
        for k in RANKS:
            alt=v.clone()
            alt[:,k:]=0.
            assert torch.equal(m.recover(v[:,:k],t),m.recover(alt,t))
        z=v.float().half().float()
        m.float()
        val=history_loss(m.recover(z,t),u,t)
        assert torch.isfinite(val)
        z0=m.encode(u,t)
        pred=m.recover(z0[:,:128].half().float(),t)
        val=history_loss(pred,u,t)
        val.backward()
        gw,gr=[sum(float(a.grad.norm()) for a in mod.parameters()) for mod in (m.write,m.read)]
        assert (gw>0)==(arm!='fixed') and gr>0
        results[arm]=dict(ideal_error=error,norms=[gw,gr],old_case=old_case(m))
    return results


def decide():
    verdict={}
    for seed in PLAN['seeds']:
        rows={a:json.loads((DEST/f'{a}-{seed}.json').read_text()) for a in PLAN['arms']}
        assert len(set(row['exposure'] for row in rows.values()))==1
        assert len(set(rows[a]['init'] for a in ['full','fixed','joint']))==1
        assert rows['full']['before']==rows['joint']['before']
        results={}
        for tag in ('joint','wide'):
            raw=rows[tag]
            test=raw['after']
            price=test['price']
            full=rows['full']['after']['price']
            absolute={}
            for key in ['ordinary','stress','all_read']:
                a=price[key] if key=='all_read' else price[key]['full']
                b=full[key] if key=='all_read' else full[key]['full']
                absolute[key]=(a['joint']>=max(.99,b['joint']-.005) and
                               a['recall']>=max(.99,b['recall']-.005) and
                               a['fpr']<=min(.005,b['fpr']+.002) and a['close']<=b['close']+.1)
            short={}
            for j,key in enumerate(['ordinary','stress']):
                def sample(a,method='learned'):
                    return torch.tensor(rows[a]['after']['price'][key]['loss_samples'][method],
                                        dtype=torch.double)
                target=sample(tag)
                bs=torch.randint(len(target),(2500,len(target)),generator=rng(8831+j))
                controls={'fixed':sample('fixed'),'full':sample('full'),
                          'cosine':sample(tag,'cosine'),'path_first':sample(tag,'path_first')}
                if tag=='wide':
                    controls['joint']=sample('joint')
                for name,baseline in controls.items():
                    ratio=1-target.mean(0)/baseline.mean(0)
                    gains=1-target[bs].mean(1)/baseline[bs].mean(1)
                    interval=torch.quantile(gains,.005,dim=0)
                    short[f'{key}_{name}']=dict(gain=ratio.tolist(),lower=interval.tolist(),
                          ok=bool((interval[:2]>.02).all() and ratio[2]>=-.02))
            checks={}
            for name,value in test['tests'].items():
                a,b,c,_=value['rates']
                checks[name]=min(a,b)>=.8 and a>=c-.02
            switch=test['switch']
            sw=min(switch[form][0] for form in ('saved','unrounded'))>=.8
            ok=all(absolute.values()) and all(c['ok'] for c in short.values())
            results[tag]=dict(absolute=absolute,short=short,price_pass=ok,tests=checks,
                              switches=sw,qualified=ok and all(checks.values()) and sw)
        verdict[seed]=results
    small=all(v['joint']['qualified'] for v in verdict.values())
    return dict(by_seed=verdict,retain=small,scale=small and all(
        v['wide']['qualified'] for v in verdict.values()))


if __name__=='__main__':
    torch.set_num_threads(1)
    action=sys.argv[1]
    assert action in ['audit','decide']
    out=audit() if action=='audit' else decide()
    save(action,out)
    print(out if action=='audit' else {k:out[k] for k in ('retain','scale')})
