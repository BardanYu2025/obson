"""Screen the joint price/time tradeoff. No alternate model selection."""
import json
from model import PLAN,REPORT,save
import numpy as np


def get(key):
    return json.loads((REPORT/(key+'.json')).read_text())


def gain(a,b,sampling):
    x,y=[np.asarray(t['per_window']['mae']) for t in (a,b)]
    assert len(x)==len(y)==192
    reduction=1-x[sampling].sum(1)/y[sampling].sum(1)
    return dict(gain=float(1-x.sum()/y.sum()),low=float(np.quantile(reduction,.025)),
                high=float(np.quantile(reduction,.975)))


def full(row):
    failures=[k for k,x in row['protect'].items()
              if not (x['joint']>=.99 and x['recall']>=.99 and x['fpr']<=.005)]
    failed=[k for k,x in row['events'].items() if x['success']!=64]
    drift=max(v['replay'] for v in row['prefix_drift'].values())
    return dict(panels=failures,events=failed,drift=drift,passed=not (failures or failed or drift>.01))


def main():
    assert get('audit')['causal']
    controls=get('controls')
    rng=np.random.default_rng(73318)
    draws={k:rng.integers(192,size=(4000,192)) for k in controls}
    out={}
    for seed in PLAN['seeds']:
        a,b=[get(k+'-'+str(seed)) for k in ('attention','dictionary')]
        for key in ('stem','initial','training','affine','steps','untrained'):
            assert a[key]==b[key]
        assert a['steps']==384
        rec=dict(attention=full(a),dictionary=full(b),screens={})
        for name,baselines in controls.items():
            new=a['preview'][name]
            peer=b['preview'][name]
            refs={**baselines,'initial':a['untrained'][name],'dictionary':peer}
            effects={k:gain(new,r,draws[name]) for k,r in refs.items()}
            balanced=refs['adaptive']
            guard=bool(new['recall']>=balanced['recall']-.01 and new['fpr']<=balanced['fpr']+.01
                       and new['order']>=balanced['order']-.02)
            matched=refs['adaptive_step']
            guard=bool(guard and new['recall']>=matched['recall']-.01 and new['fpr']<=matched['fpr']+.01
                       and new['order']>=matched['order']-.02)
            enough=all(v['gain']>=.05 and v['low']>0 for k,v in effects.items() if k!='dictionary')
            extra=effects['dictionary']
            useful=(extra['gain']>=.02 and extra['low']>0) if name=='changing' else extra['gain']>=-.02
            rec['screens'][name]=dict(effects=effects,guard=guard,advantage=enough,context=useful)
        rec['qualified']=all(rec[k]['passed'] for k in ('attention','dictionary')) and all(
           q['guard'] and q['advantage'] and q['context'] for q in rec['screens'].values())
        out[seed]=rec
    ok=all(v['qualified'] for v in out.values())
    save('decision',dict(seeds=out,recommend_gpu=ok))
    print('Recommend a GPU screen:',ok)


if __name__=='__main__':
    main()
