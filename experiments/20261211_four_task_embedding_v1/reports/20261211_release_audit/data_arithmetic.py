"""Real-data arithmetic only; no neural model or checkpoint is instantiated."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.common import sha
from src.data import Market
from src.prices import price_inputs
from src.joint import hidden_positions, mask_inputs

cache=ROOT.parents[1]/'experiments/20261207_single_period_memory_v1/runs/local_qualification'
market=Market(cache)
config=json.loads((ROOT/'configs/local-scales.json').read_text())
assert market.receipt==config['catalog_sha256']
results={}
for period,addresses in config['addresses'].items():
    rows=np.stack([market.get(a,512) for a in addresses])
    prices=rows['value'][...,:4]
    x=price_inputs(prices,rows['time'],[int(period)]*len(rows))
    b,u,d,g=np.moveaxis(np.sinh(x[...,:4].astype('f8'))/1000,-1,0)
    close=prices[:,0,0,None]*np.cumprod((1+b)*(1+g),axis=1)
    op=close/(1+b)
    rebuilt=np.stack((op,np.maximum(op,close)+op*u,np.minimum(op,close)-op*d,close),-1)
    error=float((abs(rebuilt-prices)/prices).max()*1e4)
    hidden=hidden_positions(addresses,113)[:len(addresses)]
    changed=prices.copy()
    changed[hidden]*=1.17
    counter=price_inputs(changed,rows['time'],[int(period)]*len(rows))
    a=mask_inputs(torch.from_numpy(x),torch.from_numpy(hidden)).numpy()
    c=mask_inputs(torch.from_numpy(counter),torch.from_numpy(hidden)).numpy()
    assert np.array_equal(a,c)
    assert (hidden.sum(1)==64).all()
    results[period]={'windows':len(rows),'bars':len(rows)*512,'max_input_inverse_error_bp':error,'hidden_price_counterfactual_exact':True,'hidden_fields_per_window':64,'shape':list(x.shape)}
report={'catalog_sha256':market.receipt,'script_sha256':sha(__file__),'neural_execution':False,'price_and_mask_arithmetic':results}
Path(__file__).with_name('data-arithmetic.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
