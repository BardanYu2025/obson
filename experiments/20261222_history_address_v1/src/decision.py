"""Apply the two independent predeclared tests. No denominator shared across seeds."""
import json
import numpy as np
from model import REPORT,save


def summarize(record, idx):
    sr = record['search']
    result = {'collisions':sr['collisions']}
    for task in ('copy','redraw'):
        result[task] = {}
        for arm, stats in sr[task].items():
            assert all(len(v)==256 for v in stats.values() if isinstance(v,list))
            result[task][arm] = {k:sum(v) for k,v in stats.items() if isinstance(v,list)}
    gain = {}
    for control in ('initial','arithmetic','local'):
        test = sr['redraw']
        diff = np.array(test['half']['address'])-np.array(test[control]['address'])
        lo,hi = np.quantile(diff[idx].mean(1),[.025,.975])
        gain[control]=dict(mean=float(diff.mean()),lo=float(lo),hi=float(hi))
    a = result['redraw']['half']
    b = result['copy']['half']
    result['gain'] = gain
    result['problem'] = a['choice64']/256 >= .90 and a['joint']/256 < .75
    result['geometry'] = (b['joint']/256>=.95 and a['joint']/256>=.75
                          and all(v['mean']>=.05 and v['lo']>0 for v in gain.values()))
    p = record['price']
    def ok(item):
        return item['joint']>=.99 and item['recall']>=.99 and item['fpr']<=.005
    result['failed_panels'] = {codec:[k for k,v in p.items() if not ok(v[codec])]
                                  for codec in p['stress']}
    def lost(codec):
        v=p['stress'][codec]['raw']
        return v['turns']-v['hits']
    result['stress_misses']={k:lost(k) for k in p['stress']}
    result['storage']=(not result['failed_panels']['feedback']
                       and lost('feedback')*2<=lost('half')
                       and (b['joint']-result['copy']['feedback']['joint'])/256<=.01)
    return result


def main():
    idx = np.random.default_rng(280108).integers(0,256,size=(5000,256))
    answer = {}
    ref = None
    for arm in ('sum','mass'):
        for seed in (251,252):
            tag=f'{arm}-{seed}'
            row = json.loads((REPORT/(tag+'.json')).read_text())
            assert row['mode']==arm and row['seed']==seed
            sr = row['search']
            if ref is None:
                ref=sr
            assert sr['inputs']==ref['inputs']
            for q in ('copy','redraw'):
                for k in ('local','arithmetic'):
                    assert sr[q][k]==ref[q][k]
            answer[tag]=summarize(row,idx)
        answer[arm]={name:all(answer[f'{arm}-{seed}'][name] for seed in (251,252))
                     for name in ('geometry','storage')}
        print(arm,answer[arm])
    save('decision',answer)


if __name__=='__main__':
    main()
