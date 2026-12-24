# 复算说明

在仓库根目录使用本次固定的环境。入口见 [发布协议](../../README.md)，只读的人工父权重及训练区行情缓存均在启动时验证哈希。初次执行产生的文件排他写入，已经完成时不要再次运行发布入口。独立进程重放逐项核对评估，载入 AdamW 验步数，没有再更新。

下面两段用于现有报告只读复核。在仓库根目录先设置环境。第二段只算理想报价和参数的函数，不执行神经网络。

~~~bash
E=experiments/20261224_reciprocal_attention_v1
export PYTHONPATH="$PWD/$E" PYTHONDONTWRITEBYTECODE=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m pytest -q -p no:cacheprovider "$E/tests"
~~~

~~~python
from src.identity import ROOT,read,sha,verify,CFG,emit
import numpy as np
from pathlib import Path
d=ROOT/'reports/20261224_cpu'
rev=verify()
for k in ['copied','adapted']:
 for f in read(ROOT/'experiment.json')['predecessor'][k]:
  assert sha(f['path'])==f['sha256']
def table(s,n):
 q=s['methods']
 me=q['mean']
 k=me['eligible']
 assert all(0<=z['joint']<=z['order']<=z['eligible']<=z['n'] for z in q.values())
 assert all(z['eligible']==k and z['n']==me['n'] for z in q.values())
 for a,z in q.items():
  if a!='mass':
   wrong=z['false']+z['miss']+z['late_or_early']
   assert z['n']-z['first_both']<=wrong<=2*(z['n']-z['first_both'])
   assert z['miss']+z['late_or_early']<=z['present']<=2*z['n']
   assert abs(z['first_fraction']-z['first_cell']['sum']/q['scan']['first_cell']['sum'])<1e-12
  assert abs(z['fraction']-z['cell']['sum']/q['scan']['cell']['sum'])<1e-12
 assert q['scan']['cell']['sum']>=me['n']*(4*n+3)
 assert abs(s['mean_minus_init']-(me['joint']-q['init']['joint'])/k)<1e-12
 if s['ci'] is None:return
 assert s['ci'][0]<=s['mean_minus_init']<=s['ci'][1]
 return dict(location=me['joint']/k,first=me['first_both']/me['n'],
   gain=(me['joint']-q['init']['joint'])/k,loss_vs_hard=(q['hard']['joint']-me['joint'])/k,
   visit_fraction=me['fraction'],first_fraction=me['first_fraction'],
   advantage=[1-me[a]['sum']/q['hard'][a]['sum'] for a in ['cell','first_cell']])
frozen=set()
rows={}
for arm in ('P','J'):
 for seed in (873,874):
  name=arm+'-'+str(seed)
  f=d/(name+'.json')
  m=read(f);b=read(d/('replay-'+f.name))
  assert m['release']==rev==b['release'] and b['replayed']
  assert b['report']==sha(f) and sha(ROOT/'runs'/(name+'.pt'))==m['sha']==b['sha']
  frozen.add(tuple([m['train'][z] for z in ['train_hash','exposure_hash']]+[m['results'][z]['input_hash'] for z in ['grid','rival']]))
  p=m['results']['grid'];r=m['results']['rival']
  assert all(u['price']['candles']==n*512 for u,n in [(p,256),(r,384)])
  levels={str(n):table(p[str(n)],n) for n in [64,128,512]}
  table(r['128'],128)
  t=r['128']['methods']
  assert all(4*z['all_four_exact']<=z['exact'] and z['all_four_exact']<=z['all_four_joint'] for z in t.values())
  flags=m['checks']
  assert flags['transfer']==all(flags[k] for k in ['price','locations','first','reads','swap'])
  rows[name]=dict(checks=flags,lengths=levels,rival={k:v['all_four_exact'] for k,v in t.items()})
assert len(frozen)==1
mk=read(d/'market.json')
rr=read(d/'market-replay.json')
assert sha(d/'market.json')==rr['sha'] and rr['replayed'] and mk['release']==rr['release']==rev
assert mk['prior']==sha(CFG['prior_result']['path'])
old=read(CFG['prior_result']['path'])
out={}
for period,u in mk['periods'].items():
 out[period]={}
 for n,f in u['questions'].items():
  prev=old['periods'][period]['questions'][n]
  assert f['digest']==prev['pair_digest'] and f['pairs']==prev['pairs']
  b=np.array(f['blocks'])
  assert np.all(np.diff(b[:,1:],axis=1)<=0)
  assert b[:,1].sum()==f['pairs']
  np.testing.assert_allclose(b[:,2:].sum(0)/f['pairs'],f['paired'])
  g=np.random.default_rng(CFG['seed']).integers(len(b),size=(CFG['draws'],len(b)))
  freq=np.array([np.bincount(i,minlength=len(b)) for i in g])
  for k,r in f['diff'].items():
   pos=old['methods'].index(k)
   v=np.array(prev['paired_joint']['by_block'])
   diff=(freq@b[:,4]-freq@v[:,pos+2])/(freq@b[:,1])
   np.testing.assert_allclose(np.quantile(diff,[.025,.975]),r['ci'],atol=1e-13)
   assert abs(r['mean']-(f['paired'][2]-prev['paired_joint']['means'][k]))<1e-12
  out[period][n]=dict(n=f['pairs'],counts=np.round(2*b[:,2:].sum(0)).astype(int).tolist())
passes=all(v['checks']['transfer'] for v in rows.values())
saves=all(min(k['advantage'])>=.20 for v in rows.values() for k in v['lengths'].values())
rec=dict(release=rev,identical_exposures=True,transfer=passes,save_vs_hard=saves,prefer_attention=passes and saves,artificial=rows,arithmetic=out)
assert read(d/'crosscheck.json')==rec
print('paired, replay and arithmetic verification passed',passes,saves)
~~~

~~~python
from src.identity import ROOT,read
from math import exp, log, isclose
d=ROOT/'reports/20261224_cpu'
for k in ['P-873','P-874','J-873','J-874']:
 w=read(d/(k+'.json'))['train']['trace']['2048']['keys']
 print(k)
 for n in [16,64,128,512]:
  unit=5+1/n
  alpha=w[1][0]/unit
  top=exp(alpha)/(exp(alpha)+n-1)
  assert isclose(top,1/(1+(n-1)*exp(-alpha)))
  assert (top>=.5)==(alpha>=log(n-1))
  print(n,round(3+top,5),round(unit*log(n-1),4))
~~~
