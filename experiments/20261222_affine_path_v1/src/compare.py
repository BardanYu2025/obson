"""Terminal screens. Price and order gains cannot compensate for one another."""
import json
import numpy as np
from model import PLAN,REPORT,save


def load(label):
    return json.loads((REPORT/(label+'.json')).read_text())


def by_pair(main,ref,bootstrap):
    a,b=(np.array(e['mean']['votes']) for e in (main,ref))
    delta=(a-b)/2.
    assert len(delta)==384
    lower,upper=np.quantile(delta[bootstrap].mean(1),[.025,.975])
    return dict(net=float(delta.mean()),low=float(lower),high=float(upper))


def main():
    assert load('audit')['causal']
    out={}
    passes={}
    bootstrap=np.random.default_rng(7409).integers(0,384,(4000,384))
    for seed in PLAN['seeds']:
        models={(kind,arm):load(f'{kind}-{arm}-{seed}') for kind in PLAN['fields'] for arm in PLAN['arms']}
        assert len({o['init'] for o in models.values()})==1
        assert len({o['inputs'] for o in models.values()})==1
        assert len({o['order']['fingerprint'] for o in models.values()})==1
        for (kind,arm),o in models.items():
            assert (kind,arm,seed)==(o['kind'],o['mode'],o['seed'])
            assert o['updates']==PLAN['updates']
            assert o['parameters']==models['bar','sum']['parameters']
            if arm!='sum':
                assert o['active_parameters']==o['parameters']
            p=o['price']
            def check(s):
                return s['joint']>=.99 and s['recall']>=.99 and s['fpr']<=.005
            failed={k:[name for name,v in p.items() if not check(v[k])] for k in p['ordinary']}
            events=all(o['events'][k]['success']==64 for k in ('step','reverse','opposite','wick'))
            cuts=all(o['events'][k]['pass_count']==64 for k in ('95','100','256','335'))
            ok=events and cuts and not failed['feedback']
            info=o['order']
            lead=info['trained']
            item=dict(failed=failed,events=events,cuts=cuts,price=ok,
                      read={k:lead[k]['score'] for k in ('last','mean','addressed')},
                      initial=info['initial']['mean']['score'])
            if arm in ('route','shift'):
                peer='ends' if arm=='route' else 'endshift'
                refs={'endpoint_fit':models[kind,peer]['order']['trained'],
                      'sum_fit':models[kind,'sum']['order']['trained']}
                refs.update({k:info[k] for k in ('initial','arithmetic','local','uniform','endpoints','bag')})
                gains={name:by_pair(lead,x,bootstrap) for name,x in refs.items()}
                order=lead['mean']['score']>=.60 and all(
                    v['net']>=.05 and v['low']>0 for v in gains.values())
                item.update(order=order,gains=gains,both=order and ok)
            out[f'{kind}-{arm}-{seed}']=item
    for kind in PLAN['fields']:
        for arm in ('route','shift'):
            passes[f'{kind}-{arm}']={k:all(out[f'{kind}-{arm}-{s}'][k] for s in PLAN['seeds'])
                                      for k in ('price','order','both')}
    save('decision',dict(rows=out,paired=passes))
    print(passes)


if __name__=='__main__':
    main()
