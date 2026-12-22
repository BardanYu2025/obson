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


def scores(coded,actual,upper,approx_upper,pick):
    n,m,d=coded.shape
    assert m==488
    w=np.arange(n)[:,None]
    # Include the mother-window index. Only addresses in the same state compete.
    bucket=np.concatenate([np.broadcast_to(w[:,:,None],(n,m,1)),actual],axis=2)
    rows=np.ascontiguousarray(bucket,dtype='<i4').reshape(-1,d+1)
    keys=rows.view(np.dtype((np.void,4*(d+1)))).ravel()
    unique,inv,count=np.unique(keys,return_inverse=True,return_counts=True)
    inv=inv.ravel()
    assert count.sum()==n*m
    lo=np.full(len(count),np.inf)
    hi=np.full(len(count),-np.inf)
    np.minimum.at(lo,inv,upper.ravel())
    np.maximum.at(hi,inv,upper.ravel())
    # Fixed Euclidean nearest path. Compare to observations rounded to a log basis point.
    query=actual[w,pick].astype('f8')
    norm=np.einsum('ijk,ijk->ij',coded,coded)
    scores=norm[:,None,:]-2*(query@coded.swapaxes(-1,-2))
    found=np.argmin(scores,axis=-1)
    error=np.abs(approx_upper[w,found]-upper[w,pick])
    hit=found==pick
    identifiable=(count[inv].reshape(n,m)[w,pick]==1)
    return dict(all_keys=n*m,unique_keys=len(unique),singleton=int((count==1).sum()),
                shadow_incompatible=int(count[(hi-lo)>4].sum()),
                queries=hit.size,located=int(hit.sum()),read_ok=int((error<=2).sum()),
                both=int((hit & (error<=2)).sum()),unambiguous=int(identifiable.sum()),
                missed_single=int((identifiable&~hit).sum()))


def main(folder):
    rows,times,p=extract(folder)
    price=p[:,:,:512].reshape(-1,512,4).copy()
    del p
    rng=np.random.default_rng(CFG['seed'])
    draws=np.array([rng.choice(488,CFG['queries'],replace=False) for _ in price])
    meta=dict(mothers=len(price),products=len(set(r[0] for r in rows)),
              blocks=len(set(r[2] for r in rows)),fingerprint=hashlib.sha256(draws.tobytes()).hexdigest())
    grouped={name:[] for name in CFG['columns']}
    for i in range(0,len(price),64):
        p=price[i:i+64]
        o,h,l,c=np.moveaxis(p,-1,0)
        x=np.stack([c-np.column_stack((o[:,0],c[:,:-1])),
                    o-np.column_stack((o[:,0],c[:,:-1])),h-np.maximum(o,c),np.minimum(o,c)-l],-1)
        # Whole 512-bar prefix, 4096 bytes. Search needs only the changes, then the queried wick.
        buf=(x/4.).astype('<f2').tobytes()
        assert len(buf)==len(p)*4096
        saved=np.frombuffer(buf,dtype='<f2').reshape(x.shape).astype('f8')*4
        assert np.isfinite(saved).all()
        def paths(a):
            series=np.lib.stride_tricks.sliding_window_view(a,25,axis=1)
            return series[:,:,1:]-series[:,:,:1]
        real=np.rint(paths(c)).astype('i4')
        coded=paths(saved[...,0].cumsum(1))
        for name,indices in CFG['columns'].items():
            cols=np.array(indices)-1
            grouped[name].append(scores(coded[:,:,cols],real[:,:,cols],x[:,12:500,2],
                  saved[:,12:500,2],draws[i:i+len(p)]))
    result={}
    for name,items in grouped.items():
        t={k:sum(z[k] for z in items) for k in items[0]}
        t['ceiling']=t['unique_keys']/t['all_keys']
        t['exact_and_wick']=t['both']/t['queries']
        t['eligible_for_cost_study']=t['ceiling']>=.95 and t['exact_and_wick']>=.95
        result[name]=t
    REPORT.mkdir(parents=True,exist_ok=True)
    out=dict(meta=meta,counts=result)
    with (REPORT/'support.json').open('x') as fp:
        json.dump(out,fp,indent=2,allow_nan=False)
        fp.write('\n')
    print(out)


if __name__=='__main__':
    main(Path(sys.argv[1]))
