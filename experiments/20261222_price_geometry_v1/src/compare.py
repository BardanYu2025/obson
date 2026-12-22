import json
import numpy as np
from model import PLAN,REPORT,save


def main():
    rows={}
    rng=np.random.default_rng(762)
    for question,n in [('four',384),('untouched',2048)]:
        boot=rng.integers(n,size=(4000,n),dtype=np.int32)
        samples={}
        for name,ref in PLAN['replay'].items():
            data=json.loads((REPORT/(name+'.json')).read_text())
            assert data['verified']==ref and data['steps']==1536
            samples[name]=data['results'][question]
        assert len({x['fingerprint'] for x in samples.values()})==1
        assert len({x['level']['correct'] for x in samples.values()})==1
        scores={}
        for name,x in samples.items():
            wins=lambda k:np.array(x[k]['wins'])
            fit=wins('trained')
            assert len(fit)==n and int(fit.sum())==x['trained']['correct']
            effects={}
            for k in ('initial','local','level'):
                gain=fit-wins(k)
                low,high=np.quantile(gain[boot].mean(1),[.025,.975])
                effects[k]=dict(gain=float(gain.mean()),low=float(low),high=float(high))
            scores[name]=dict(correct=int(fit.sum()),effects=effects,
                  supported=bool(fit.mean()>=.8 and all(v['gain']>=.05 and v['low']>0
                                              for v in effects.values())))
        rows[question]=scores
    keys=['joint-'+str(s) for s in PLAN['seeds']]
    keep=all(r[k]['supported'] for r in rows.values() for k in keys)
    save('decision',dict(tables=rows,support_extra_geometry=keep,prior_gpu_decision_changed=False))


if __name__=='__main__':
    main()
