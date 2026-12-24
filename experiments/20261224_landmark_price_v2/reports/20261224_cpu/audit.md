# 误报与真实同价算术复核

事后补充诊断，冻结的原决定不变。仓库根目录，先按[发布说明](../../README.md)准备父包和行情文件，复原四份人工快照及原评分报告。下文只读复算，将新摘要打印至终端，与 [recheck.json](recheck.json) 比较。未使用外部模型或开发行情。

~~~bash
Y=experiments/20261224_landmark_price_v2
A=experiments/20261224_mirror_roll_v1/runs/mirror-roll-cpu.tar.gz
M=experiments/20261224_price_geometry_gpu_v1/runs/offline/test-remote/inputs
V=experiments/20261224_landmark_price_v1
export PYTHONPATH="$PWD/$Y" PYTHONDONTWRITEBYTECODE=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python - "$A" "$M" "$V" <<'PY'
import sys
from pathlib import Path
import numpy as np
from src.run import *
from src.price import turns
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
arch,source,prev=map(Path,sys.argv[1:])
d=ROOT/'reports/20261224_cpu'
rev=verify()
a=read(d/'decision.json')
mk=read(d/'market.json')
old=read(prev/'reports/20261224_cpu/market.json')
assert old['total']==mk['total'] and old['by_product']==mk['by_product']
for f,v in read(ROOT/"configs/tape.json").items():
 assert sha(source/f)==v['sha256']
bars=np.memmap(source/'bars.i8',dtype='<i8',mode='r').reshape(-1,5)
tot={}
for p,c,k,split,start,n in read(source/'runs.json'):
 if split!='train' or n<512 or k not in [1,5,15]: continue
 q=bars[start:start+n//512*512,4].reshape(-1,512)
 delta=np.diff(q)
 l,r=delta[:,:-1],delta[:,1:]
 ties=(l==0)|(r==0)
 nonturn=(np.sign(l)*np.sign(r)>=0)
 tot.setdefault(str(k),np.zeros(5,np.int64))[:]+=np.array([len(q),delta.size,(delta==0).sum(),ties.sum(),nonturn.sum()])
summary={}
for period,bins in tot.items():
 n,n_pairs,pairs,ties,nonturn=map(int,bins)
 rec=mk["total"][period]
 assert n==rec[0]
 summary[period]=dict(windows=n,adjacent=n_pairs,equal=pairs,flat_adjacent_fraction=pairs/n_pairs,nonturn=nonturn,nonturn_next_to_tie=ties,at_risk_fraction=ties/nonturn,mean_gain=[v/rec[1] for v in rec[2:5]],farthest_worse_fraction=rec[6]/rec[1])
x,t=candles(stream(CFG['grid_seed']),CFG['examples'],512)
v=turns(x)
dx=x[:,:,3].diff(dim=1)
same=(dx[:,:-1]==0)|(dx[:,1:]==0)
results={}
with torch.no_grad():
 for name,row in a['table'].items():
  raw=read(d/(name+'.json'))
  assert a['files'][name]==sha(d/(name+'.json'))
  arm,s=name.split('-')
  m=parent(arch,arm,int(s))
  f=ROOT/'runs'/(name+'.pt')
  assert sha(f)==raw['sha']
  st=torch.load(f,map_location='cpu',weights_only=True)
  w=st['w']
  ms=models(int(s))
  for key,net in ms.items():net.load_state_dict(st['ms'][key])
  z=pack(m,x)
  pos=torch.tensor(raw['grid']['results']['T']['addresses'])
  saved=store(z,w,pos)
  assert torch.equal(pos,shortlist(saved,w)[0])
  y=decode(saved,w)
  assert price(x,y,t)==raw['grid']['price_after']
  predicted=turns(y)
  fp=(predicted!=0)&(v==0)
  bad=fp&(~same)
  err=(y[:,:,3]-x[:,:,3]).abs()/t
  controls={k:sum(u==v for u,v in zip(raw[k]['results']['G']['addresses'],raw[k]['results']['T']['addresses'])) for k in ['walk','grid','turns','shake']}
  results[name]=dict(inferred=fp.sum().item(),nonturn=(v==0).sum().item(),nonturn_next_to_tie=same.sum().item(),error_without_tie=bad.sum().item(),max_close_ticks=float(err.max()),max_unequal_pair_sign_errors=int(((dx!=0)&(dx.sign()!=y[:,:,3].diff(dim=1).sign())).sum()),exact_same_address_as_G=controls,grid_turn_false=raw['grid']['price_after']['turn_false'],spike95=raw["spike"][2])
print(summary)
print([(k,r['inferred'],r['nonturn'],r['nonturn_next_to_tie'],r['error_without_tie'],r['max_close_ticks']) for k,r in results.items()])
assert read(d/"recheck.json")==dict(kind='supplementary_only_no_gate_change',release=rev,decision_sha256=sha(d/'decision.json'),prior_market_reproduced=True,train_price_arithmetic=summary,checks=results)
print("复核一致")
PY
~~~
