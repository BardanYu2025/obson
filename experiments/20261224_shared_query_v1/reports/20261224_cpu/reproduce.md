# 复核本次条件读取

使用项目根目录中原有环境、原提交和只读缓存。早期价格只做数组运算，真实模型权重和 GPU 均未执行。启动前发布检查与单元测试均通过。

~~~bash
E=experiments/20261224_shared_query_v1
M=experiments/20261224_price_geometry_gpu_v1/runs/offline/test-remote/inputs
PY=.venv/bin/python
export PYTHONPATH="$PWD/$E"
export PYTHONDONTWRITEBYTECODE=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$PY" -m pytest -q -p no:cacheprovider "$E/tests"
"$PY" -c 'from src.identity import verify; print(verify())'
~~~

初次发布时按下列顺序运行。已存在的报告保留，写入采用排他创建。全量重放重新生成早期方向、交叉矩、系数、主对照首读和精读记录、所有诊断和配对、日期分组，核对整个 JSON。没有跨平台逐位重放的保证。对称矩阵的重复特征值可能有多个合法的特征向量，编码和读取须使用同一版本的全局统计与特征分解。仅通过本机此版本的检查。

~~~bash
"$PY" -m src.study "$M" run && "$PY" -m src.study "$M" replay
~~~

在上述环境将下一段送入 "$PY" 的标准输入可只读重算。检查每个来源文件指纹、早期品种互斥、样本数量、每组尺度系数正规方程及所有配对区间。区间复核使用每次抽到时间组的次数加权。对照[上轮](../../../20261224_first_read_v1/reports/20261224_cpu/result.json)共同方法的全量分组分数、逐折数据地址、投影表以及每个时期的片段与配对摘要。两次均按同一版本的缓存和同一顺序。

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
from pathlib import Path
prior=Path(pre['parent'])/'reports/20261224_cpu/result.json'
previous=read(prior)
def old_groups(new,old):
 assert old['n']==new['n']
 if not old['n']:return
 for name in previous['methods']:
  np.testing.assert_allclose(new['means'][name],old['means'][name],rtol=1.e-9,atol=1.e-13)
  u=np.array(new['by_block'])[:,2+a['methods'].index(name)]
  v=np.array(old['by_block'])[:,2+previous['methods'].index(name)]
  np.testing.assert_allclose(u,v,rtol=1.e-9,atol=1.e-13)
res={}
for period,r in a['periods'].items():
 assert r['prior']+r['skipped']+r['n']==CFG['sources'][period]
 assert r['n_values']==r['n']*2048==sum(f['late'] for f in r['folds'])*2048
 symbols=sum([f['symbols'] for f in r['folds']],[])
 assert len(symbols)==len(set(symbols))
 assert sum(f['early'] for f in r['folds'])==r['prior']*3
 verify_blocks(r['price'],True)
 verify_blocks(r['capture'])
 old=previous['periods'][period]
 old_groups(r['price'],old['price'])
 for f0,f in zip(old['folds'],r['folds'],strict=True):
  assert all(f0[j]==f[j] for j in ['early','late','address','symbols','table'])
  g=np.array(f['coef_gram'])
  np.testing.assert_allclose(g[:2,:2]@f['mix'],g[:2,2],rtol=1e-8,atol=1e-11)
  np.testing.assert_allclose(np.diag(g)[:2]*f['single'],g[:2,2],rtol=1e-8,atol=1e-11)
 for length,q in r['questions'].items():
  oq=old['questions'][length]
  assert all(oq[j]==q[j] for j in ['unambiguous','pairs','position_digest','pair_digest'])
  assert q['pairs']*2<=q['unambiguous']<=q['n']==r['n']*{'64':7,'128':3,'512':1}[length]
  for k in ['natural_order','natural_joint','paired_order','paired_joint','both']:
   s=q[k]
   assert s['n']==q['unambiguous' if k.startswith('natural') else 'pairs']
   verify_blocks(s)
   old_groups(s,oq[k])
  if q['pairs']:
   for k in a['methods']:
    assert q['both']['means'][k]<=q['paired_joint']['means'][k]<=q['paired_order']['means'][k]
 p=r['price']['means']
 t=r['questions']['64']['paired_joint']
 gate=r['verdict']
 assert gate['all_pass']==all(v for k,v in gate.items() if k!='all_pass')
 assert t['n']==r['questions']['64']['pairs']
 res[period]=dict(n=r['n'],products=len(symbols),old_reads_recomputed=True,total_gain=1-p['shared']/p['fixed'],earlier_fixed_errors=old['fine']['fixed']['mismatches'],plain_fixed_errors=r['plain']['fixed']['mismatches'],criteria=gate)
out=dict(release=verify(),result=sha(d/'result.json'),verified=True,prior=sha(prior),periods=res)
assert read(d/'crosscheck.json')==out
~~~

## 事后拆分

只用上面已经生成的分组计数，把未命中分成先后错和先后对但位置错。区间仍按原日期组重抽。没有重新读入行情或生成新记录。

~~~python
from src.identity import ROOT,read,CFG
import numpy as np
r=read(ROOT/'reports/20261224_cpu/result.json')
nms=r['methods']
for length in ['64','128','512']:
 q=r['periods']['1']['questions'][length]
 order=np.array(q['paired_order']['by_block'])
 joint=np.array(q['paired_joint']['by_block'])
 assert np.array_equal(order[:,:2],joint[:,:2])
 groups=order.shape[0]
 ix=np.random.default_rng(CFG['seed']).integers(groups,size=(10000,groups))
 pop=2*order[:,1]
 print(length,'subjects',int(sum(pop)))
 for k in ['fixed','shared','adaptive','extra_eight']:
  j=nms.index(k)+2
  err1=pop-2*order[:,j]
  err2=2*(order[:,j]-joint[:,j])
  hits=2*joint[:,j]
  assert np.array_equal(err1+err2+hits,pop)
  print(k, [int(sum(b)) for b in [err1,err2,hits]])
  if k=='fixed': old=[err1,err2,hits]
  if k=='shared':
   for t,s in zip([err1,err2,hits],old):
    d=t-s
    print(int(sum(d)),round(100*sum(d)/sum(pop),4), np.round(100*np.quantile(d[ix].sum(1)/pop[ix].sum(1),[.025,.975]),4))
 print('joint each side in pair:',[round(100*q['both']['means'][k],3) for k in ['fixed','shared']])
~~~
