# 独立算术复查

从同一冻结输入重做资格、分期和读价、选边。主程序按向量化数组分箱，此处按窗口逐个建字典，远端时间内积改为从两端逐对相减，影线目标改用 (H+L−O−C)/(H−L−|C−O|)。核对 1、5、15 分钟各期题数、窗数和 24、24、10 个非空市场块的全部方法均值。本机这些分块均值最大差为零。再按原分块重抽复算全部区间，误差界 10⁻¹²。对人工题检查目标与常量、背景及两处局部方向的内积为零。复现使用仓库根目录和[发布说明](../../README.md)的输入。

~~~bash
H=experiments/20261224_context_read_value_v1
M=experiments/20261224_price_geometry_gpu_v1/runs/offline/test-remote/inputs
export PYTHONPATH="$PWD/$H" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python - "$M" <<'PY'
import sys
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
from src.identity import read, sha, verify, ROOT, CFG
src=Path(sys.argv[1])
d=ROOT/'reports/20261224_cpu'
market=read(d/'market.json')
c=read(d/'capacity.json')
assert market['release']==c['release']==verify()
for f,meta in read(ROOT/'configs/tape.json').items():
 assert sha(src/f)==meta['sha256']
rows=c['rows']
for shift in [0,37]:
 r=[z for z in rows if z['shift']==shift]
 t=np.array([z['target'] for z in r])
 v=np.array([[1,z['context'],*z['fields']] for z in r])
 assert len(t)==8 and (t@v==0).all() and (t@t==16)
def s(x):return int(x>0)-int(x<0)
def mins(day):return int(np.datetime64(day,'m').astype(int))
splits=[mins(day) for day in ['2019-01-01','2021-01-01','2022-10-01']]
tape=np.memmap(src/'bars.i8',dtype='<i8',mode='r').reshape(-1,5)
runs=read(src/'runs.json')
for period,actual in market['periods'].items():
 k=int(period)
 store=[[],[],[]]
 for product,contract,step,part,start,n in runs:
  if k!=step or part!='train':continue
  for row in range(start,start+n-511,512):
   clock,o,h,l,close=tape[row:row+512].T
   end=int(clock[-1])+k-1
   part_no=sum(end>=q for q in splits)
   if part_no!=sum(int(clock[0])>=q for q in splits): continue
   R=h-l
   a,b=320,511
   loc=np.flatnonzero((o[a-1:b-1]==o[a+1:b+1])&(close[a-1:b-1]==close[a+1:b+1])&(R[a-1:b-1]==R[a+1:b+1]))+a
   if len(loc)==0: continue
   weighted=lambda ar: sum((255-2*j)*(int(ar[255-j])-int(ar[j])) for j in range(1,128))
   group=[]
   for t in loc.tolist():
    if clock[t]-clock[t-1]!=k or clock[t+1]-clock[t]!=k: continue
    if any(R[i]<=abs(o[i]-close[i]) for i in [t-1,t,t+1]):continue
    def detail(i):
     return (int(h[i]+l[i]-o[i]-close[i]))/int(R[i]-abs(close[i]-o[i]))
    left=t-1
    local=tuple(map(s,(close[left]-o[left],close[t]-o[t],o[t]+close[t]-o[left]-close[left],R[t]-R[left])))
    base=local+(s(close[255]-close[0]),s(weighted(R)))
    key=base+(s(weighted(close)),)
    group.append((local,base,key,s(detail(left)),s(detail(t+1)),detail(t)))
   if group: store[part_no].append((end,group))
 assert [len(p) for p in store]==[r['usable'] for r in actual['counts']]
 assert [sum(len(q) for _,q in part) for part in store]==[r['questions'] for r in actual['counts']]
 if not store[-1]: continue
 table=defaultdict(lambda:[0.,0.])
 choose=defaultdict(lambda:[0.,0.])
 def add(tbl,key,value,w):
  tbl[key][0]+=value*w
  tbl[key][1]+=w
 def avg(tbl,keys):
  for key in keys:
   if key in tbl:
    v,f=tbl[key]
    return v/f
  return 0.
 for _,questions in store[0]:
  for u,b,k0,i,j,y in questions:
   for key in (u,b,('l',b,i),('r',b,j)):add(table,key,y,1/len(questions))
 def pred(u,b,i,j):return [avg(table,keys) for keys in ([b,u],[('l',b,i),b,u],[('r',b,j),b,u])]
 for _,questions in store[1]:
  for u,b,k0,i,j,y in questions:
   _,a,r=pred(u,b,i,j)
   for key in (u,b,k0):add(choose,key,(a-y)**2-(r-y)**2,1/len(questions))
 blocks=defaultdict(list)
 for end,questions in store[2]:
  err=[]
  for u,b,k0,i,j,y in questions:
   raw,left,right=pred(u,b,i,j)
   routed=[right if avg(choose,path)>0 else left for path in [[u],[b,u],[k0,b,u]]]
   errors=[(p-y)**2 for p in [raw,left,right,*routed,(left+right)/2]]
   err.append(errors+[min(errors[1:3])])
  blocks[end//40320].append(np.mean(err,axis=0))
 worst=0.
 for r in actual['block_totals']:
  q=blocks[r['block']]
  assert len(q)==r['windows']
  worst=max(worst,float(np.max(abs(np.mean(q,axis=0)-np.asarray(r['losses'])/len(q)))))
 assert worst<1e-10
 print(period,len(blocks),'max discrepancy',worst,flush=True)
PY
.venv/bin/python - <<'PY'
from src.identity import read, ROOT, sha, verify
import numpy as np
doc=ROOT/'reports/20261224_cpu/market.json'
ref=read(doc)
assert verify()==ref['release']
r=ref['periods']['1']
def law(rec):
    a=rec["errors"]
    mixed=a["two_reads"]
    base=(a["left"]+a["right"])/2
    return {"constant":mixed,"linear":a["order"]-base,"quadratic":base-mixed,
            "relative_to_blind":1-mixed/a["blind"]}
out={"market_sha256":sha(doc),"posthoc":True,"period":1,
     "unit":"squared normalized wick allocation",
     "rule":"M + lambda * (order - M), M = 0.5(left + right)",
     "all":law(r['summary']),"by_year":[law(y) for y in r['by_year']]}
for period,v in ref['periods'].items():
    blocks=v.get('block_totals')
    if not blocks: continue
    sizes=np.array([b['windows'] for b in blocks],float)
    errs=np.array([b['losses'] for b in blocks])
    rng=np.random.default_rng(241227)
    ix=rng.integers(len(blocks),size=(10000,len(blocks)))
    avg=errs[ix].sum(1)/sizes[ix].sum(1)[:,None]
    names=['blind','left','right','local','volatility']
    for i,k in enumerate(names):
        np.testing.assert_allclose(np.quantile(avg[:,i]-avg[:,5],[.025,.975]),v['contrasts'][k]['interval'],rtol=0,atol=1e-12)
    if period=='1':
        deriv=avg[:,5]-(avg[:,1]+avg[:,2])/2
        out["illustrative_linear_interval"]=np.quantile(deriv,[.025,.975]).tolist()
        out["illustrative_blind_less_mean_interval"]=np.quantile(avg[:,0]-avg[:,6],[.025,.975]).tolist()
print(out)
PY
~~~
