# 第 251 步 · 资格、拟合上限与两端读数的事后交叉核验

本步骤只重算已封存地址的开盘缺口数量、矩阵秩、原目标最优值和区间内直接读数，不参与事前过线判定。工作目录为仓库根目录。变量按实验 README 的 P 和 E，另设 S 为实验 src，M 为同一价格缓存，QA 为同一匿名排除清单。使用相同的 NumPy 版本和单线程环境。

~~~bash
"$P" - "$S" "$M" "$QA" "$E/runs/study.json" <<'PY'
import sys,json,numpy as np
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from windows import collect,addresses
from base import digest
market=collect(Path(sys.argv[2]),Path(sys.argv[3])); j=json.load(open(sys.argv[4]))
for key,sizes in [('early',[32]),('later',[64,96]),('other',[64,96])]:
 rows=market[key]
 for n in sizes:
  meta,prods=addresses(rows,n)
  pane=j['early'] if key=='early' else j['panels'][key+str(n)]
  assert pane['addresses']==digest(meta.tolist())
  totals=np.zeros((7,7));yy=0;wz=np.zeros((7,31))
  gaps=0; counts=np.zeros(4); mis=0
  for i in range(0,len(meta),1024):
   sub=meta[i:i+1024]
   prices=np.stack([rows[k][3][start-1:start+n,1:] for k,start in sub[:,:2]])
   a=np.log(prices/prices[:,:1,3:])*1e4
   o,h,l,c=a[:,1:,:].transpose(2,0,1)
   d=np.diff(a[:,:,3],axis=1);g=o-a[:,:-1,3];r=h-l
   gaps+=np.count_nonzero(prices[:,1:,0]!=prices[:,:-1,3])
   def cross(u,v):return ((np.cumsum(u,axis=1)-u)*v-(np.cumsum(v,axis=1)-v)*u).sum(1)
   def t(u):return u@(n-1-2*np.arange(n))
   f=np.column_stack([(h+l-o-c).sum(1),cross(d,g),cross(d,r),t(d),cross(g,r),t(g),t(r)])
   y=c[:,:-1]-c[:,[-1]]*(np.arange(1,n)/n)
   if key=='early':
    yy+=(y*y).sum();totals+=f.T@f;wz+=f.T@y
   else:
    def sg(x):return np.sign(x)*(abs(x)>1e-8)
    sign=sg(f@j['early']['models']['joint']['q'])
    base=sg(f@j['early']['models']['clock']['q'])
    cnt=sg(sg(y).sum(1))
    ext=sg(h.max(1)+l.min(1)-c[:,-1])
    counts += [cnt@sign,ext@sign,(sign!=base).sum(),(cnt*ext).sum()]
  if key=='early':
   vals=np.linalg.eigvalsh(wz.T@np.linalg.pinv(totals)@wz)/yy
   assert abs(vals[-1]-j['early']['models']['joint']['value'])<1e-9
   print('Rank',np.linalg.matrix_rank(totals),'price optimum',vals[-1])
  else:
   calc=[round(pane['stats'][k]['mean']*2*len(meta)) for k in ['count_joint','extent_joint','flip_clock','question_alignment_half']]
   calc[2]/=2
   print('independent local full precision',counts,'from FP32 record',calc)
  print('g != 0',key,n,gaps,'/',n*len(meta),flush=True)
PY
~~~

按先后顺序，各板第一问、第二问的总分相对一半之差乘二，分别为 35104 和 26220、12139 和 8844、8563 和 6438、2847 和 2080。两种计算逐板总分相同，不能据此说每一段回答完全相同。时间与交互两种读数相互不同的次数，全精度段内直接算分别为 2、0、0、0，单精度前缀保存后读为 6、0、1、0。
