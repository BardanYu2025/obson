# 合成恒等式复算

从项目根用与协议相同的环境运行。枚举符号、错误方向、独立噪声和重复候选，与真实价格的四格判定独立。

~~~bash
ASR=experiments/20270101_local_relation_v2/src
P=.venv/bin/python
"$P" - "$ASR" <<'PY'
import sys,itertools
sys.path.insert(0,sys.argv[1])
from local import *
z=np.array(list(itertools.product((-1.,1.),repeat=8)))
x=z[:,:7,None]
eps=z[:,7:]
def err(x,y,b):
 g,d=encode(x,y,b)
 r=np.concatenate([x,y[:,None]],1)
 assert np.abs(invert(g,d,b)-r).max()<1e-13
 blind=(y-product(b,x))**2
 out=invert(g,np.zeros_like(d),b)
 joint=((out-r)**2).sum((1,2))
 assert np.allclose(joint,(d*d).sum(1))
 return np.array([blind.mean(),joint.mean()])
for rho in (1.,.5,.0):
 R=[];S=[]
 for j,k in itertools.product(range(7),(-1.,1.)):
  y=k*rho*x[:,j]+np.sqrt(1.-rho**2)*eps
  b=np.zeros((len(z),7)); b[:,j]=k
  r=np.c_[z[:,:7],y];S.append(r.T@r/len(z))
  R.append(np.array([err(x,y,v) for v in (b*rho,b,-b)]))
 assert np.allclose(np.mean(S,0),np.eye(8))
 print(rho, np.mean(R,0).round(8).tolist())
# noise-only, double variance, falsely improved first write
for a in (0.,1.,10.):
 b=np.zeros((len(z),7));b[:,0]=a
 print("independent",a,err(x,np.sqrt(2)*eps,b).tolist())
print("duplicate, novel and joint-only")
u=z[:,0];v=z[:,1]; t=u+v
m=np.c_[u,u,v];S=m[:,:1]
r=m-S@np.linalg.pinv(S)@m
r[:,0:2]=0.0 if np.abs(r[:,:2]).max()<1e-13 else np.nan
print("new gains",np.divide(np.mean((t-u)[:,None]*r,axis=0)**2,(r*r).mean(0),out=np.zeros(3),where=(r*r).mean(0)>0))
assert np.allclose((z[:,:7].T@(u*v))/len(u),0)
print("XOR invisible", ((u*v)**2).mean())
PY
~~~

按顺序给出每个相关水平的盲读和联合误差。三行依次代表盲读最优方向、单位正确方向、反向。然后令真实目标与候选相互独立。

~~~text
1.0 [[0.0, 0.0], [0.0, 0.0], [4.0, 2.0]]
0.5 [[0.75, 0.6], [1.0, 0.5], [3.0, 1.5]]
0.0 [[1.0, 1.0], [2.0, 1.0], [2.0, 1.0]]
independent 0.0 [2.0000000000000004, 2.0000000000000004]
independent 1.0 [2.9999999999999996, 1.4999999999999998]
independent 10.0 [102.0, 1.0099009900990095]
duplicate, novel and joint-only
new gains [0. 0. 1.]
XOR invisible 1.0
~~~
