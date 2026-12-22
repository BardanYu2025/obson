import json
import math
import sys
import torch
from functions import generated,rng
from pairs import test_set
from path import Memory,mul,conj,unit,frames,scan
from run import CFG,REPORT,save,restore


def algebra():
    torch.manual_seed(217)
    a=torch.randn(3,513,3,dtype=torch.float64)
    u=unit(a)
    p=scan(u)
    h=torch.tensor([1.,0.,0.,0.],dtype=u.dtype)
    serial=[]
    for k in range(513):
        h=mul(u[:,k],h)
        serial.append(h)
    err=float((p-torch.stack(serial,1)).abs().max())
    assert err<1e-11
    k=torch.randn(3,4,dtype=torch.float64)
    q=torch.randn(3,4,dtype=torch.float64)
    direct=k
    for j in range(95,512):
        direct=mul(u[:,j],direct)
    s=(direct*q).sum(-1)
    fast=(mul(conj(p[:,511]),q)*mul(conj(p[:,94]),k)).sum(-1)
    assert (s-fast).abs().max()<1e-10
    # Two different axes and two equal axes. Explicitly detect longer-period collisions.
    a,b=unit(torch.eye(3,dtype=torch.float64)[:2])
    one=torch.tensor([1.,0.,0.,0.],dtype=torch.float64)
    ab=mul(b,a)
    ba=mul(a,b)
    powers=scan(a.expand(1,8,4))[0]
    assert abs(float((ab-ba).norm())-1)<1e-12
    assert (powers[:7]-one).norm(dim=-1).min()>.5
    assert (powers[-1]-one).norm()<1e-12
    return dict(prefix_error=err,score_error=float((s-fast).abs().max()),
                ab=ab.tolist(),ba=ba.tolist(),repeat_distances=(powers-one).norm(dim=1).tolist())


def checks():
    out={'algebra':algebra()}
    for name,(n,r,noise,count) in CFG['cases'].items():
        x,y,size=test_set(n,r,noise,6972+r+n+int(noise),count)
        # Independently reconstruct the answer from the visible candle coordinates alone.
        gap=x[...,1]
        idx=(gap.abs()==2).long().argmax(2,keepdim=True)
        key=(gap.gather(2,idx).squeeze(2)*x[:,:,-1,0]).sign()
        answer=(x[...,2]*(gap==key[:,:,None])).sum(-1)
        assert torch.equal(answer,y)
        assert (size>.49).all()
        out[name]=dict(families=count,oracle_error=0.)
    for mode in ('path','local','sum','deep'):
        torch.manual_seed(329)
        m=Memory(mode).double()
        x=generated(rng(39305),3,length=33).double()
        z=m.writer.write(x)
        a=restore(z,m.writer,True)
        assert (x-a).abs().max()<1e-10
        short=m.writer.write(x[:,:13])
        changed=x.clone()
        changed[:,13:]*=13
        assert (m.writer.write(changed)[:,:13]-short).abs().max()<1e-10
        assert (m.writer.write(x,last=True)-z[:,-1:]).abs().max()<1e-10
        y=x.clone()
        y[:,-1,3]+=8
        def masked(v):
            w=v.clone()
            w[:,-1,3]=0
            return m.writer.write(w)
        assert torch.equal(masked(y),masked(x))
        assert (m.reader.recover(z)[:,:13]-m.reader.recover(short)).abs().max()<1e-10
        m.float()
        m.zero_grad(set_to_none=True)
        v=m.guess(x.float())
        v.square().mean().backward()
        grad=float(sum(p.grad.norm() for p in m.writer.parameters() if p.grad is not None))
        assert grad>0 and math.isfinite(grad)
        assert all(p.grad is None for p in m.reader.parameters())
        if mode!='deep':
            assert m.writer.recall.frame.weight.grad.norm()>0
        out[mode]=dict(ideal=float((x-a).detach().abs().max()),writer_grad=grad)
    return out


def verdict():
    result={}
    for seed in CFG['seeds']:
        rows={a:json.loads((REPORT/f'{a}-{seed}.json').read_text()) for a in CFG['arms']}
        assert len({x['common'] for x in rows.values()})==1
        assert len({x['init'] for tag,x in rows.items() if tag!='deep'})==1
        assert len({x['inputs'] for x in rows.values()})==1
        chosen=rows['path']
        tests=chosen['tests']
        control=rows['plain']
        prices={}
        for case in ('ordinary','stress','prefix_actual'):
            new=chosen['price'][case]
            old=control['price'][case]
            prices[case]=bool(new['joint']>=max(.99,old['joint']-.005)
                         and new['recall']>=max(.99,old['recall']-.005)
                         and new['fpr']<=min(.005,old['fpr']+.002)
                         and new['close']<=old['close']+.1)
        cases={k:tests[k]['hit']>=.8 and tests[k]['relative']<=.25 for k in CFG['cases']}
        far=tests['far']
        compare={tag:rows[tag]['tests']['far'] for tag in ('local','sum','null','plain','deep')}
        compare['init']=chosen['zero']['far']
        compare.update({m:tests[m] for m in ('intervention_local','intervention_sum')})
        q=torch.tensor(far['losses'],dtype=torch.double)
        b=torch.tensor(far['base'],dtype=torch.double)
        bootstrap=torch.randint(len(q),(2500,len(q)),generator=rng(76004))
        comparisons={}
        for tag,baseline in compare.items():
            assert baseline['base']==far['base']
            d=torch.tensor(baseline['losses'],dtype=torch.double)-q
            low=float(torch.quantile(d[bootstrap].sum(1)/b[bootstrap].sum(1),.005))
            comparisons[tag]=dict(lower=low,passed=low>.1)
        conditions=dict(price=all(prices.values()),order=all(cases.values()),visible=far['visible_hit']>=.8,
                        observations=far['observed_last_mae']<=.5,
                        controls=all(v['passed'] for v in comparisons.values()))
        result[seed]=dict(conditions=conditions,price=prices,by_case=cases,paired=comparisons,
                          passed=all(conditions.values()))
    return dict(retain=all(r['passed'] for r in result.values()),by_seed=result)


if __name__=='__main__':
    torch.set_num_threads(1)
    task=sys.argv[1]
    assert task in ('audit','decide')
    d=checks() if task=='audit' else verdict()
    save(task,d)
    print(d)
