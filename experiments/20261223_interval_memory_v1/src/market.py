"""Past-only training-region arithmetic. No network, optimizer or learned coefficients."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from .address import parents, B

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/20261223_cpu"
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



def panel(folder):
    rows, times, prices = extract(folder)
    x, t = prices[:,1], times[:,1]
    symbol = np.array([r[0] for r in rows])
    block = np.array([r[2] for r in rows])
    assert len(x)==BOUND['train_fn']['pairs']
    assert np.all(t[:, -1]<np.datetime64('2022-10-01','m').astype('i8'))
    assert np.all(np.diff(t,axis=1)>0) and np.isfinite(x).all()
    for pr in np.unique(symbol):
        u = t[symbol==pr]
        u = u[u[:,0].argsort()]
        assert (u[1:,0]>u[:-1,-1]).all()
    return x,t,symbol,block
