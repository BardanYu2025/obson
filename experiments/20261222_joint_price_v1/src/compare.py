"""Predeclared terminal decisions. No reruns chosen by test results."""
import json
import numpy as np
from model import PLAN,REPORT,save


def load(name):
    return json.loads((REPORT/(name+'.json')).read_text())


def price(row):
    def good(s):
        return s['joint']>=.99 and s['recall']>=.99 and s['fpr']<=.005
    failed={k:[name for name,r in row['price'].items() if not good(r[k])]
            for k in ('half','feedback','single','arithmetic')}
    bad=[k for k,r in row['events'].items() if r.get('success',r.get('pass_count'))!=64]
    return dict(failed=failed,bad_events=bad,ok=not (failed['feedback'] or bad))


def gain(x,y,boot):
    d=np.array(x['wins'])-np.array(y['wins'])
    return dict(net=float(d.mean()),low=float(np.quantile(d[boot].mean(1),.025)))


def main():
    assert load('audit')['causal']
    market=load('market')
    rng=np.random.default_rng(4533)
    boot=rng.integers(0,384,(4000,384))
    draws=rng.integers(0,64,(4000,64))
    out={}
    for seed in PLAN['seeds']:
        runs={k:load(f'{k}-{seed}') for k in PLAN['arms']}
        for k in ('inputs','init','parameters','reader'):
            assert len({r[k] for r in runs.values()})==1
        for k in ('order','relation'):
            assert len({r[k]['fingerprint'] for r in runs.values()})==1
        for arm,r in runs.items():
            assert (r['mode'],r['seed'],r['updates'])==(arm,seed,PLAN['updates'])
            assert r['inputs']==PLAN['trace'][str(seed)]
            assert r['relation']['rule_raw']==384
        flags={k:price(v) for k,v in runs.items()}
        rel=runs['joint']['relation']
        item=rel['trained']
        refs={label:rel[label] for label in ('initial','local','level','shear')}
        refs.update({k:r['relation']['trained'] for k,r in runs.items() if k!='joint'})
        gains={k:gain(item,r,boot) for k,r in refs.items()}
        relation=item['all4']>=192 and all(v['net']>=.05 and v['low']>0 for v in gains.values())
        def errors(row):
            return np.array([c['turns']-c['hits']+c['false'] for c in row['casewise']])
        counts={k:errors(v) for k,v in runs.items()}
        effects={}
        for k in PLAN['arms']:
            if k=='row':
                continue
            d=counts['row']-counts[k]
            improved=bool(d.sum()>=.2*counts['row'].sum() and np.quantile(d[draws].sum(1),.025)>0)
            effects[k]=dict(fewer=int(d.sum()),low=float(np.quantile(d[draws].sum(1),.025)),
                            supported=bool(improved and flags[k]['ok'] and flags['row']['ok']))
        out[seed]=dict(price=flags,transfer=bool(relation and flags['joint']['ok']),gains=gains,
                       transfer_wins=item['all4'],price_gain=effects)
    transfer=all(v['transfer'] for v in out.values())
    better=[k for k in PLAN['arms'] if k!='row' and
            all(v['price_gain'][k]['supported'] for v in out.values())]
    # A pure recall win must also solve a price problem left open by direct storage.
    real_need=market['local']['recall']<.99 or market['local']['fpr']>.005 or (
        market['local']['wrong']>.01*market['local']['bars'])
    save('decision',dict(seeds=out,transfer=transfer,price_gain=better,arithmetic_shortfall=real_need,
         recommend_gpu=bool(market['domain_ready'] and (transfer or (better and real_need)))))


if __name__=='__main__':
    main()
