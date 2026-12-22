import json
import numpy as np
from model import REPORT,PLAN,save


def read(name):
    return json.loads((REPORT/(name+'.json')).read_text())


def verdict(row):
    tests=row['tests']
    price={}
    for lab in ['ordinary','stress','shifted','repeated','prefix']:
        q=tests[lab]
        price[lab]=(q['joint']>=.99 and q['recall']>=.99 and q['fpr']<=.005
                    and q['jump']>=.95 and q['early']>=.99 and q['wick']<=.20 and q['step']<=.20)
    steps=tests['events']
    change={k:steps[k]['rate']>=.90 for k in ['step','reverse','opposite','wick']}
    for k in ['95','100','256','335']:
        change[k]=steps[k]['pass_count']/steps[k]['n']>=.90
    mismatch=all(tests[name]['joint']-tests[name+'_swapped']['joint']>=.5
                 for name in ('ordinary','stress'))
    return dict(price=price,change=change,mismatch=mismatch,
                capable=all(price.values()) and all(change.values()) and mismatch)


def paired(row,base):
    result={}
    for case in ['stress','repeated']:
        x=np.asarray(row['tests'][case]['per_path_close'])
        b=np.asarray(base['tests'][case]['per_path_close'])
        ids=np.random.default_rng(27541).integers(len(b),size=(PLAN['boot'],len(b)))
        assert b.min()>=0 and b[ids].sum(1).min()>0
        ratio=1-x[ids].sum(1)/b[ids].sum(1)
        lower,upper=np.quantile(ratio,[.005,.995])
        result[case]=dict(relative=float(1-x.sum()/b.sum()),interval=[float(lower),float(upper)],
                          better=bool(lower>.10))
    return result


def main():
    assert set(read('checks'))==set(PLAN['arms'])
    comparison={}
    for seed in PLAN['seeds']:
        d={a:read(f'{a}-{seed}') for a in PLAN['arms']}
        for a,row in d.items():
            assert row['mode']==a and row['seed']==seed and row['updates']==PLAN['updates']
        for attr in ['init','inputs','parameters','reader']:
            assert len({v[attr] for v in d.values()})==1
        comparison[seed]={}
        for a,row in d.items():
            report=verdict(row)
            report['vs']={alt:paired(row,d[alt]) for alt in ('point','soft','sum') if alt!=a}
            comparison[seed][a]=report
    consistent={a:all(v[a]['capable'] for v in comparison.values()) for a in PLAN['arms']}
    unique_gain={a:consistent[a] and all(all(z['better'] for control in v[a]['vs'].values()
                         for z in control.values()) for v in comparison.values())
                 for a in ['ridge','linear','mass']}
    save('decision',dict(by_seed=comparison,both=consistent,additional_gain=unique_gain))
    print('Both seeds pass',consistent,'beyond controls',unique_gain)


if __name__=='__main__':
    main()
