# 复核第一眼算术

以下操作都在同一项目根目录。用原提交、只读缓存和原版本环境。没有真实网络、训练权重或 GPU。报告和原始缓存不删除、不改写。新进程重算比较全部汇总、样例、表和地址指纹。特征向量的符号用最大绝对分量统一，跨平台的浮点特征分解不保证字节相同。

~~~bash
C=experiments/20261224_first_read_v1
M=experiments/20261224_price_geometry_gpu_v1/runs/offline/test-remote/inputs
PY=.venv/bin/python
export PYTHONPATH="$PWD/$C"
export PYTHONDONTWRITEBYTECODE=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$PY" -m pytest -q -p no:cacheprovider "$C/tests"
"$PY" -c 'from src.identity import verify; print(verify())'
~~~

首发在该实验还没有输出时按下列次序执行。结果均已存在，写出采用排他创建，不能覆盖。

~~~bash
"$PY" -m src.study "$M" run && "$PY" -m src.study "$M" replay
~~~

复核时在上述环境把各段 Python 分别送入 "$PY" 标准输入。所有段只读。总量与配对区间按时间组重复次数重算，另查源指纹。核价是事后单位解释，使用旧交付中绑定的合约静态快照。它没有替换原判。

## 事前判断的独立汇总

~~~python
from src.identity import ROOT, CFG, verify, sha, emit, read
import numpy as np
d=ROOT/'reports/20261224_cpu'
a=read(d/'result.json')
assert read(d/'replay.json')==dict(release=verify(),sha256=sha(d/'result.json'),all_equal=True)
assert a['release']==verify()
pre=read(ROOT/'experiment.json')['predecessor']
for f in [*pre['copied'],*pre['adapted'],pre['release'],pre['prior_review']]:
 assert sha(f['path'])==f['sha256']
def verify_blocks(section,ratio=False):
 b=np.asarray(section['by_block'])
 if section['n']==0:
  assert not len(b)
  return
 assert b[:,1].sum()==section['n']
 np.testing.assert_allclose(section['effective'],section['n']**2/(b[:,1]@b[:,1]))
 result=b[:,2:].sum(0)/b[:,1].sum()
 np.testing.assert_allclose([section['means'][k] for k in a['methods']],result,atol=1e-15)
 if 'vs' not in section:return
 samples=np.random.default_rng(CFG['seed']).integers(len(b),size=(10000,len(b)))
 freq=np.array([np.bincount(r,minlength=len(b)) for r in samples])
 total=freq@b[:,1:]
 for k,r in section['vs'].items():
  i=a['methods'].index(k)
  if ratio:
   x=1-total[:,2]/total[:,i+1]
   u=1-result[1]/result[i]
  else:
   x=(total[:,2]-total[:,i+1])/total[:,0]
   u=result[1]-result[i]
  assert abs(r['mean']-u)<1e-12
  np.testing.assert_allclose(np.quantile(x,[.025,.975]),r['ci'],rtol=0,atol=2e-12)
res={}
for period,r in a['periods'].items():
 assert r['prior']+r['skipped']+r['n']==CFG['sources'][period]
 assert r['n_values']==r['n']*2048==sum(f['late'] for f in r['folds'])*2048
 symbols=sum([f['symbols'] for f in r['folds']],[])
 assert len(symbols)==len(set(symbols))
 assert sum(f['early'] for f in r['folds'])==r['prior']*3
 verify_blocks(r['price'],True)
 for length,q in r['questions'].items():
  assert q['pairs']*2<=q['unambiguous']<=q['n']==r['n']*{'64':7,'128':3,'512':1}[length]
  for k in ['natural_order','natural_joint','paired_order','paired_joint','both']:
   s=q[k]
   assert s['n']==q['unambiguous' if k.startswith('natural') else 'pairs']
   verify_blocks(s)
  if q['pairs']:
   for k in a['methods']:
    assert q['both']['means'][k]<=q['paired_joint']['means'][k]<=q['paired_order']['means'][k]
 p=r['price']['means']
 t=r['questions']['64']['paired_joint']
 gate=r['verdict']
 assert gate['all_pass']==all(v for k,v in gate.items() if k!='all_pass')
 assert t['n']==r['questions']['64']['pairs']
 res[period]=dict(n=r['n'],products=len(symbols),coefficient_gain=1-p['adaptive']/p['same_count'],address_cost=(p['adaptive']-p['free_address'])/p['fixed'],net_gain=1-p['adaptive']/p['fixed'],criteria=gate)
out=dict(release=verify(),result=sha(d/'result.json'),verified=True,periods=res)
assert read(d/'crosscheck.json')==out
~~~

## 事后价格单位边界

~~~python
from pathlib import Path
import numpy as np
from decimal import Decimal
from src.identity import CFG,read,ROOT,verify,sha,emit
d=ROOT/'reports/20261224_cpu'
old=Path('experiments/20261224_price_geometry_gpu_v1')
p=old/'runs/offline/delivery-ticks.json'
meta=old/'configs/binding.json'
assert sha(p)==read(meta)['table_sha']
assert sha(meta)==read(old/'release.json')['files']['configs/binding.json']
ticks=read(p)
m=p.parent/'test-remote/inputs'
for k,v in read(ROOT/'configs/tape.json').items():
 assert sha(m/k)==v['sha256']
t=np.memmap(m/'bars.i8',mode='r',dtype='<i8').reshape(-1,5)
runs=read(m/'runs.json')
data=read(d/'result.json')
start=int(np.datetime64(CFG['split'],'m').astype(int))
out={}
for period,r in data['periods'].items():
 k=int(period)
 grids=[]
 missing=off=0
 for product,contract,step,split,pos,n in runs:
  if split!='train' or step!=k:continue
  for i in range(pos,pos+n-511,512):
   if t[i,0]<start:continue
   tick=Decimal(str(ticks.get(contract,0)))*10000
   if tick<=0 or tick!=int(tick):
    missing+=1
   elif np.any(t[i:i+512,1:] % int(tick)):
    off+=1
   else:grids.append(int(tick))
 assert len(grids)+off+missing==r['n']
 worst={mode:f['max_unit_error']/min(grids) for mode,f in r['fine'].items()}
 out[period]=dict(verified=len(grids),missing=missing,off_grid=off,min_unit_tick=min(grids),upper_bound_ticks=worst,individuals=r['n_values'],unequal_percent={k:100*v['mismatches']/r['n_values'] for k,v in r['fine'].items()})
res=dict(release=verify(),use="post_hoc_unit_interpretation_only",table=sha(p),binding=sha(meta),scope=out)
assert read(d/'price_units.json')==res
~~~

## 下一个设计条件的两个数学例子

依次给出能从第一坐标判断方向与无法判断方向时，固定读法、从第一坐标决定第二个读取方向、提前看完真值再选的总体平均平方误差。

~~~python
import numpy as np
from itertools import product
for informative in (True,False):
    rows=[]
    for side,sign,coin in product((-1,1),repeat=3):
        active=(side if informative else coin)==1
        rows.append([2*side,sign*active,sign*(not active)])
    x=np.asarray(rows,float)
    fixed=np.linalg.eigvalsh(x.T@x/len(x))[0]
    shared=sum(np.linalg.eigvalsh(m.T@m/len(x))[0] for m in
               (x[x[:,0]==a,1:] for a in (-2,2)))
    oracle=np.minimum(x[:,1]**2,x[:,2]**2).mean()
    assert np.allclose([fixed,shared,oracle],[.5,0. if informative else .5,0.])
    print(informative,fixed,shared,oracle)
~~~
