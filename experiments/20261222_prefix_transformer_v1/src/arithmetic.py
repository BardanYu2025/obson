"""Training-only raw prices. No neural dependency or learned transform."""
import hashlib
import json
from pathlib import Path
import numpy as np
from source import get

ROOT = Path(__file__).resolve().parents[1]


def ohlc(x):
    r, gap, u, l = x.transpose(2,0,1)
    c = np.cumsum(r, 1)
    o = c - r + gap
    return np.stack((o, np.maximum(o,c)+u.clip(min=0), np.minimum(o,c)-l.clip(min=0), c), -1)


def basis(n):
    i = np.arange(n)
    w = np.cos(np.pi / n * i[None, :] * (i[:, None] + .5)) * np.sqrt(2/n)
    w[:,0] /= np.sqrt(2)
    return w


def mix(x, undo):
    b = len(x)
    q = x.reshape(b,8,8,8,4)
    for j, n in enumerate([8,8,8,4], 1):
        a = q.swapaxes(j,-1)
        w = basis(n)
        q = (a @ (w.T if undo else w)).swapaxes(j,-1)
    return q.reshape(b,512,4)


def turn(x):
    r = np.diff(x[:,:,3], axis=1)
    return ((r[:,1:] < -.5) & (r[:,:-1] > .5)).astype(int) - (
        (r[:,1:] > .5) & (r[:,:-1] < -.5)).astype(int)


def main():
    cache, items = get(512)
    idx, product, block = map(np.array, zip(*items))
    sha = hashlib.sha256(idx.astype('<i8').tobytes()).hexdigest()
    assert sha == json.loads((ROOT/'configs/source.json').read_text())['market_order']
    result = dict(address_sha=sha, windows=len(idx), products=len(set(product)),
                  blocks=len(set(block)), computed={})
    for ix in np.array_split(idx, 200):
        q = cache['x'][ix[:,None] + np.arange(1,513),:4]
        assert np.isfinite(q).all() and (q>0).all()
        y = np.log(q/q[:,0:1,0:1])*1e4
        o,h,l,c = y.transpose(2,0,1)
        prior = np.pad(c[:,:-1], ((0,0),(1,0)))
        x = np.stack((c-prior,o-prior,h-np.maximum(o,c),np.minimum(o,c)-l),-1)
        assert np.abs(ohlc(x)-y).max() < 1e-8
        ref = turn(y)
        for method in ('local', 'orthogonal', 'levels'):
            a = x if method == 'local' else mix(x,False) if method == 'orthogonal' else y
            buf = a.astype('<f2')
            assert np.isfinite(buf).all() and buf.nbytes == 4096 * len(q)
            val = buf.astype(np.float64)
            if method == 'orthogonal':
                val = mix(val, True)
            val[:,0,1 if method != 'levels' else 0] = 0.
            z = val if method == 'levels' else ohlc(val)
            err = np.abs(y-z)
            z_turn = turn(z)
            gap = np.abs(x[...,1]) > 5.
            joint = err.max(-1) <= 5.
            res = result['computed'].setdefault(method, {})
            for key,value in dict(bars=joint.size, joint=joint.sum(), gaps=gap.sum(),
                                  jump_hit=(gap & joint).sum(), turns=(ref!=0).sum(),
                                  hit=((ref!=0) & (ref==z_turn)).sum(),
                                  negatives=(ref==0).sum(), false=((ref==0)&(z_turn!=0)).sum(),
                                  last_close_error=err[:,-1,3].sum(),
                                  above_half=(err.max(-1)>.5).sum()).items():
                res[key] = res.get(key,0) + value.item() if hasattr(value,'item') else res.get(key,0)+value
            res['max_bp'] = max(float(err.max()),res.get('max_bp',0))
    out = ROOT/'reports'/'20261222_cpu'
    out.mkdir(parents=True, exist_ok=True)
    with (out/'arithmetic.json').open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(result)


if __name__ == '__main__':
    main()
