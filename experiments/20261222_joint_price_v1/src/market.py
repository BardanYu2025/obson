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

def measures(p, y):
    err=abs(p-y)
    def turns(x):
        d=np.diff(x[...,3],axis=1)
        return (((d[:,:-1]>.5)&(d[:,1:]<-.5)).astype(int)
               -((d[:,:-1]<-.5)&(d[:,1:]>.5)).astype(int))
    a,b=turns(p),turns(y)
    flags=(a!=0)
    bad=(a!=b)&flags
    extra=(b!=0)&~flags
    return dict(bars=int(np.prod(p.shape[:-1])),close_mae=float(err[...,3].mean()),
                turns=int(flags.sum()),negative=int((~flags).sum()),miss=int(bad.sum()),
                false=int(extra.sum()),wrong=int((err.max(-1)>5).sum()),
                affected_windows=int((bad|extra).any(1).sum()),
                recall=float(1-bad.sum()/flags.sum()),fpr=float(extra.sum()/(~flags).sum()))


def main(folder):
    rows,times,prices=extract(folder)
    p=prices[:,:,:512].reshape(-1,512,4)
    p=p-p[:,:1,:1]
    o,h,l,c=np.moveaxis(p,-1,0)
    prev=np.column_stack([np.zeros(len(c)),c[:,:-1]])
    x=np.stack([c-prev,o-prev,h-np.maximum(c,o),np.minimum(c,o)-l],-1)
    level=np.stack([c,c-o,x[...,2],x[...,3]],-1)
    assert (x[...,2:]>=0).all() and np.isfinite(x).all()
    def rebuild(arr, local):
        a,b,u,d=np.moveaxis(arr,-1,0)
        cc=a.cumsum(1) if local else a
        oo=cc-a+b if local else cc-b
        return np.stack([oo,np.maximum(oo,cc)+u,np.minimum(oo,cc)-d,cc],-1)
    assert np.max(abs(rebuild(x,True)-p))<1e-8
    assert np.max(abs(rebuild(level,False)-p))<1e-8
    rounded=lambda a:(a/4.).astype('f2').astype('f8')*4
    recovered=rounded(x)
    direct=rounded(level)
    assert np.isfinite(direct).all() and np.isfinite(recovered).all()
    blocks,n=np.unique([r[2] for r in rows],return_counts=True)
    eff=float(n.sum()**2/(n@n))
    quant=lambda a:np.quantile(np.abs(a),[.5,.99,.999,1.]).tolist()
    result=dict(binding=BOUND,windows=len(p),blocks=len(blocks),effective=eff,
                products=len(set(r[0] for r in rows)),period_minutes=1,
                start=str(times.min().astype('datetime64[m]')),end=str(times[:,:,:512].max().astype('datetime64[m]')),
                level=measures(p,rebuild(direct,False)),local=measures(p,rebuild(recovered,True)),
                q99_fields=[quant(a) for a in np.moveaxis(x,-1,0)],close=quant(c))
    result['domain_ready']=result['products']>=20 and eff>=16
    REPORT.mkdir(parents=True,exist_ok=True)
    with (REPORT/'market.json').open('x') as handle:
        json.dump(result,handle,allow_nan=False,indent=2)
        handle.write('\n')
    print(result,flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]))
