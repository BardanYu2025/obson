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


def fields(p):
    o,h,l,c = np.moveaxis(p,-1,0)
    lower = np.minimum(o,c)-l
    upper = h-np.maximum(o,c)
    assert (lower>=0).all() and (upper>=0).all()
    # Secondary shape control, insensitive to multiplying all log ranges by a constant.
    signed = np.divide(lower-upper,h-l,out=np.zeros_like(h),where=h>l)
    return lower,signed,h-l


def contrasts(x):
    """x is pairs x early/late x 512. Answer only on the later member."""
    assert x.shape[1:] == (2,512)
    y = x[:,1,-1]
    local = x[:,1,-33:-1].mean(1)
    older = x[:,:,:-33]   # 479, not one single observation in common with local
    assert older.shape[2] == 479
    older_same = older[:,1].mean(1)
    older_swap = older[:,0].mean(1)
    first = older[:,1,:239].mean(1)
    last = older[:,1,-239:].mean(1)
    return y,dict(local=local,real=.5*(local+older_same),swap=.5*(local+older_swap),
                  nearer=.5*(local+last),farther=.5*(local+first))


def rows_for_status(p):
    down,signed,span = fields(p)
    def similar(v):
        return (np.min(v,1)>0) & (np.max(v,1)<=1.25*np.min(v,1))
    ok = similar(span[:,:,-33:-1].mean(2)) & similar(span[:,:,:-33].mean(2))
    ok &= abs(p[:,1,-1,3]-p[:,0,-1,3]) <= 1.e4*np.log(1.05)
    return ok,contrasts(down),contrasts(signed)


def stats(values, blocks, symbols, nboot):
    ids, rev = np.unique(blocks,return_inverse=True)
    if not len(ids):
        return {"n":0,"usable":False}
    grouped = lambda z: np.bincount(rev,weights=z,minlength=len(ids))
    weights = np.bincount(rev).astype('f8')
    unique = np.unique(symbols)
    matrix = np.random.default_rng(77190).multinomial(len(ids),np.ones(len(ids))/len(ids),size=nboot)
    err = {k:grouped(v*v) for k,v in values.items()}
    eff = float(weights.sum()**2/(weights@weights))
    status = dict(n=len(blocks),blocks=len(ids),effective=eff,products=len(unique),
                  usable=bool(eff>=16 and len(unique)>=20),
                  rmse={k:float(np.sqrt(v.sum()/len(blocks))) for k,v in err.items()},
                  mae={k:float(abs(v).mean()) for k,v in values.items()},
                  support={str(k):int(v) for k,v in zip(ids,weights)})
    for new,base in [('real','local'),('real','swap'),('nearer','farther')]:
        delta = err[base]-err[new]
        denom = matrix @ err[base]
        assert (denom>0).all()
        frac = matrix @ delta / denom
        better = values[base]**2-values[new]**2
        count = sum(float(better[symbols==s].sum())>0 for s in unique)
        status[new+'_vs_'+base] = dict(reduction=float(delta.sum()/err[base].sum()),
                interval=np.quantile(frac,[.0025,.9975]).tolist(),
                block_wins=int((delta>0).sum()),product_wins=count,
                per_block_sse=[[int(k),float(err[new][i]),float(err[base][i])] for i,k in enumerate(ids)])
    return status


def main(folder):
    rows,times,prices = extract(folder)
    results = [rows_for_status(prices[:,:,i:i+512]) for i in CFG['offsets']]
    matched = np.stack([r[0] for r in results],1)
    blocks = np.broadcast_to(np.array([r[2] for r in rows])[:,None],matched.shape)
    products = np.broadcast_to(np.array([r[0] for r in rows])[:,None],matched.shape)
    dates = times[:,1,np.array(CFG['offsets'])+511].astype("datetime64[m]")
    report = dict(verified=BOUND,parents=len(rows),queries=int(dates.size),
                  start=str(dates.min()),end=str(dates.max()),offsets=CFG['offsets'])
    for j,tag in [(1,"lower"),(2,"asymmetry")]:
        errors = {k:np.stack([r[j][1][k]-r[j][0] for r in results],1) for k in results[0][j][1]}
        for label,mask in [('all',np.ones_like(matched)),('matched',matched)]:
            result = stats({k:v[mask] for k,v in errors.items()},blocks[mask],products[mask],CFG["boot"])
            result['parents']=int(mask.any(1).sum())
            report[tag+'_'+label] = result
            print(tag,label,result['n'],result.get('rmse'),flush=True)
        def positive(k):
            return all(report[tag+'_'+l]['usable'] and report[tag+'_'+l][k]['interval'][0]>0
                       for l in ['all','matched'])
        report[tag+'_beyond_local_and_swap'] = positive('real_vs_local') and positive('real_vs_swap')
        report[tag+'_recency'] = positive('nearer_vs_farther')
    REPORT.mkdir(parents=True,exist_ok=True)
    with (REPORT/'market.json').open('x') as f:
        json.dump(report,f,allow_nan=False,indent=2)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
