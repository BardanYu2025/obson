"""Fixed screen. Both seeds must qualify separately. Do not promote a trained model."""
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
plan = json.loads((root/'configs/plan.json').read_text())
folder = root/'reports/20261222_cpu'


def read(name):
    return json.loads((folder/(name+'.json')).read_text())


def usable(c):
    panels = ('standard','stress','roll','all_prefixes')
    return dict(joint=all(c[k]['joint'] >= (.9 if k=='standard' else .8) for k in panels),
                remote=all(c[k]['remote']>=.75 for k in panels),
                gap=all(c[k]['jumps']>=.75 for k in panels),
                turns=all(c[k]['recall']>=.90 and c[k]['fpr']<=.05 for k in panels),
                detail=all(c[k]['wick']<=.2 and c[k]['step']<=.2 for k in panels),
                length=all(x['joint']>=.75 for x in c['by_length']),
                swap=all(c[k]['joint'] - c[k+'_swap']['joint']>=.5 for k in panels[:2]))


def compare(a,b):
    # No benefit asserted if the extra module cannot beat the simpler setup.
    panels = ('standard','stress','roll','all_prefixes')
    safe = all(a[k][f] >= b[k][f]-.01 for k in panels
               for f in ('joint','remote','jumps','recall')) and all(
        a[k]['fpr']<=b[k]['fpr']+.005 for k in panels)
    better = all(a[k]['close'] <= .9*b[k]['close'] and
                 a[k]['step'] <= b[k]['step']+.01 for k in ('stress','all_prefixes'))
    return dict(protected=safe, benefit=better)


def main():
    checks = read('check')
    assert checks['state']['prefixes']==512 and read('arithmetic')['windows']==32771
    decision = {}
    for seed in plan['seeds']:
        rows = {k: read(f'{k}-{seed}') for k in plan['arms']}
        assert len(set(x['stream'] for x in rows.values()))==1
        assert len(set(x['rotation_init'] for x in rows.values()))==1
        assert rows['S']['init']==rows['P']['init']
        assert all(x['grad_reached']==x['learned_parameters'] for x in rows.values())
        c = {k:x['checkpoints'][str(plan['steps'])] for k,x in rows.items()}
        decision[seed] = dict(checks={k:usable(c[k]) for k in c},
                              compare={key:compare(c[key[0]],c[key[1]]) for key in ('SP','SL','WS','WL')},
                              observed_lengths=sum(n>0 for n in rows['S']['histogram']))
    eligible = {k:all(all(v['checks'][k].values()) for v in decision.values()) for k in plan['arms']}
    gain = {k:all(all(v['compare'][k].values()) for v in decision.values()) for k in ('SP','SL','WS','WL')}
    out = dict(decision=decision, synthetic_only=eligible, paired=gain,
               support_decoder_attention=eligible['S'] and gain['SP'] and gain['SL'],
               support_more_parameters=eligible['W'] and gain['WS'] and gain['WL'])
    with (folder/'verdict.json').open('x') as f:
        json.dump(out, f, indent=2)
    print(out)


if __name__ == '__main__':
    main()
