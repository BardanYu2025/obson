"""Past-only training-region arithmetic. No network, optimizer or learned coefficients."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from address import parents, B

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/20261222_cpu"
CFG = json.loads((ROOT / "configs/plan.json").read_text())
BOUND = json.loads((ROOT / "configs/binding.json").read_text())


def extract(folder):
    for filename, ref in BOUND["cache"].items():
        with (folder / filename).open("rb") as fh:
            assert hashlib.file_digest(fh, 'sha256').hexdigest() == ref
    a = np.memmap(folder / "bars.bin",mode="r",dtype=[("m","<i4"),("x","<f8",7)])
    rows = parents(a, json.loads((folder / "catalog.json").read_text())["runs"], "train")
    reserved = set(np.unique([j[2] for j in rows])[:24])
    rows = [j for j in rows if j[2] not in reserved]
    ref = BOUND["train_fn"]
    assert hashlib.sha256(json.dumps(rows,separators=(",",":")).encode()).hexdigest() == ref["addresses"]
    ix = np.array([r[3:5] for r in rows])[:,:,None] + np.arange(735)
    times = a['m'][ix].astype('i8')
    assert (times[:,0,-1] < times[:,1,0]).all()
    assert (times[:,1]-times[:,0] == np.array([r[5] for r in rows])[:,None]*10080).all()
    assert (times // B == np.array([r[2] for r in rows])[:,None,None]).all()
    prices = 1.e4 * np.log(a["x"][ix,:4])
    grid = np.ascontiguousarray(np.rint(prices*100).astype('i8'))
    check = hashlib.sha256((str(grid.shape)+str(grid.dtype)).encode())
    check.update(memoryview(grid).cast('B'))
    assert check.hexdigest() == ref["grid"]
    assert np.isfinite(prices).all()
    return rows,times,prices


def main(folder):
    from baselines import quantize,recover,bars,totals,combine,book,score
    test=np.random.default_rng(91).normal(size=(40,4)).astype('f4')
    explicit=((test[:,None]-book()[None])**2).sum(2)
    assert np.array_equal(score(test,book()).argmax(1),explicit.argmin(1))
    rows,times,p=extract(folder)
    # Same grids verified, later member only, every parent used once.
    a=p[:,1,:512].copy()
    del p
    a-=a[:,:1,:1].copy()
    _,inv,n=np.unique([r[2] for r in rows],return_inverse=True,return_counts=True)
    blocks=len(n)
    products=len(set(r[0] for r in rows))
    effective=float(n.sum()**2/(n@n))
    out=dict(n=len(a),blocks=blocks,effective=effective,products=products,results={},
             start=str(times[:,1,0].min().astype('datetime64[m]')),
             end=str(times[:,1,511].max().astype('datetime64[m]')))
    for mode in CFG['modes']:
        if mode in ('candle','extrema'):
            y=bars(a,mode)
        else:
            payload=quantize(a,mode)
            y=recover(payload,len(a),512,mode)
            # Only the first 73 rows are supplied to both sides of this comparison.
            short=a[:8,:73]
            assert np.array_equal(recover(quantize(short,mode),8,73,mode),y[:8,:73])
        stats=totals(a,y)
        result=combine(stats)
        result['by_block']={k:np.bincount(inv,weights=v).tolist() for k,v in stats.items()}
        out['results'][mode]=result
        print(mode,result['mae'],result['joint'],result['recall'],result['fpr'],result['order'],flush=True)
        del y
    all_scores=list(out['results'].values())
    best=min(r['mae'] for r in all_scores)
    out['screen']=bool(products>=20 and effective>=16 and best>=.5 and
                       all(v['recall']<.99 or v['fpr']>.005 or v['joint']<.99 for v in all_scores))
    REPORT.mkdir(parents=True,exist_ok=True)
    with (REPORT/'market.json').open('x') as fp:
        json.dump(out,fp,indent=2,allow_nan=False)
        fp.write('\n')
    print('Room for an artificial screen',out['screen'])


if __name__=='__main__':
    main(Path(sys.argv[1]))
