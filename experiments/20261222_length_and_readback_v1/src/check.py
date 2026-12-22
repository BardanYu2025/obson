"""Independent arithmetic checks, then matched summary. Never loads any market samples."""
import json
import sys
import torch
import numpy as np
from length import CFG,REPORT,expand,usage,save,rng,Memory,split_read,train_pair
from market import rows_for_status


def checks():
    torch.set_num_threads(1)
    torch.manual_seed(23018)
    m = Memory('path')
    d = {}
    with torch.no_grad():
        for n in (32,64):
            x,y,other = train_pair(rng(n),7,n,2)
            u = expand(x,2,rng(n+1))
            assert u.shape == (7,512,4) and torch.equal(u[:,-1],x[:,-1])
            padded = torch.nn.functional.pad(x,(0,0,512-n,0))
            a = usage(m,x)[0]
            b = usage(m,padded)[0][:,-n:]
            drift = float((a-b).abs().max())
            assert drift < 1.e-4
            raw = x.clone()
            raw[:,-1,3] = y
            z = m.writer.write(raw)
            assert torch.allclose(split_read(m,z,True,True),raw,atol=3.e-6)
            for mix in (0,1):
                v = [split_read(m,z,mix,i) for i in (0,1)]
                assert torch.equal(v[0][...,:3],v[1][...,:3])
            d[n] = drift
    # A changed target wick must not enter any forecast or eligibility filter.
    p = np.zeros((2,2,512,4))
    p[...,1]=1
    p[...,2]=-1
    a = rows_for_status(p)
    assert a[0].all()
    p[:,1,511,2]=-2
    b = rows_for_status(p)
    assert np.array_equal(a[0],b[0])
    for i in (1,2):
        assert not np.array_equal(a[i][0],b[i][0])
        assert all(np.array_equal(a[i][1][k],b[i][1][k]) for k in a[i][1])
    # Known old/near and swapped levels verify endpoints and direction.
    p[:,0,:479,2]=-5
    p[:,1,:239,2]=-4
    p[:,1,240:479,2]=-3
    _,(y,f),_ = rows_for_status(p)
    assert np.all(y==2) and np.all(f["local"]==1) and np.all(f["swap"]==3)
    assert np.all(f["nearer"]==2) and np.all(f["farther"]==2.5)
    return dict(tests_passed=True,max_score_difference=d)


def join():
    answers = {}
    for seed in CFG['seeds']:
        r,l = [json.loads((REPORT/f'{m}-{seed}.json').read_text()) for m in CFG['modes']]
        assert all(r[k]==l[k] for k in ('inputs','init','steps'))
        assert r['actual_mask']!=l['actual_mask']
        assert r['final']==CFG['replay'][str(seed)]['final']
        a,b = r['tests']['far'],l['tests']['far']
        assert a['base']==b['base']
        diff = np.array(a['losses'])-np.array(b['losses'])
        index = np.random.default_rng(11255).integers(len(diff),size=(CFG['boot'],len(diff)))
        interval = np.quantile(diff[index].sum(1)/np.array(a['base'])[index].sum(1),[.005,.995])
        answers[seed] = dict(interval=interval.tolist(),long_improves=bool(interval[0]>.1))
        for row in (r,l):
            exams = row['tests']
            p = row['price']['stress']
            assert exams['padded']['original_logit_drift']<1.e-3
            answers[seed][row['mode']]=dict(
                dilution=exams['padded']['source_mass']<.5*exams['short']['source_mass']
                    and exams['padded']['relative']>exams['short']['relative']+.1,
                matrix_recovers_close=p['matrix']['close']<.1*p['learned']['close'],
                switch_checks={k:exams[k]['hit']>=.8 and exams[k]['relative']<=.25 for k in CFG['cases']},
                independent_protection=all(row['price'][k]['learned']['joint']>=.99
                    and row['price'][k]['learned']['recall']>=.99
                    and row['price'][k]['learned']['fpr']<=.005 for k in ('ordinary','stress')))
    return answers


if __name__ == '__main__':
    cmd = sys.argv[1]
    assert cmd in ('checks','join')
    result = checks() if cmd=='checks' else join()
    save(cmd,result)
    print(result)
