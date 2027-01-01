# 有限枚举

与真实数据的两问独立。第一部分逐一核对五段、每段三种实际误差与全部读取排列。第二部分在四个等概率背景上给三段各自条件均值、方差。令隐藏量取均值加减标准差各半即可实现。三列为总收益、原位置补价贡献和重排贡献。四行展开零至三段，使用有理数，空和取零。

~~~bash
P=.venv/bin/python
"$P" - <<'PY'
import itertools
from fractions import Fraction as F
def loss(v,o,k):return sum(v[i] for i in o[k:])
def regret(v,o):
    order=sorted(o,key=lambda i:-v[i])
    direct=sum(loss(v,o,k)-loss(v,order,k) for k in range(len(v)+1))
    pairs=sum(max(v[j]-v[i],0) for i,j in itertools.combinations(o,2))
    return direct,pairs
count=0
for v in itertools.product((0,1,4),repeat=5):
    for o in itertools.permutations(range(5)):
        a,b=regret(v,o)
        assert a==b
        count+=1
print(count,'orders with ties or zero included')
# four contexts, three candidate segments, two-dimensional residuals -> scalar example per segment
mean=((1,-1,0),(1,1,2),(-2,0,0),(0,1,-1))
var=((1,0,9),(4,1,0),(0,4,1),(4,0,0))
for k in range(4):
    m=[sum(F(r[j],4) for r in mean) for j in range(3)]
    v=[sum((var[i][j]+(mean[i][j]-m[j])**2)/4 for i in range(4)) for j in range(3)]
    a=sorted(range(3),key=lambda i:-v[i])
    old=loss(v,a,k)
    new=mp=rp=F(0)
    for mu,s in zip(mean,var):
        b=sorted(range(3),key=lambda i:-s[i])
        new+=F(loss(s,b,k),4)
        mp+=sum((mu[i]-m[i])**2 for i in a[k:])/4
        rp+=F(loss(s,a,k)-loss(s,b,k),4)
    assert old-new==mp+rp and all(z>=0 for z in (mp,rp))
    print(k,old-new,mp,rp)
PY
~~~

~~~text
29160 orders with ties or zero included
0 27/8 27/8 0
1 39/8 15/8 3
2 31/16 11/16 5/4
3 0 0.0 0
~~~

## 事后反例

两段相同的聚合四价，只能优先读一段。两行依次为读平台和读孤峰后尚余的四价平方误差、严格峰位置列表，从零编号。该算术用于解释两种目标并不等价，不计入主比较。

~~~bash
P=.venv/bin/python
"$P" - <<'PY'
import numpy as np
def film(close):
 c=np.array(close,float)
 return np.c_[np.r_[0,c[:-1]],np.full(8,2.),np.full(8,-2.),c]
a=film([0,0,1,1,1,1,0,0])
b=film([0,0,1.5,0,0,0,0,0])
blank=film([0]*8)
for p in [a,b,blank]:
 assert (p[:,1]>=p[:,[0,3]].max(1)).all() and (p[:,2]<=p[:,[0,3]].min(1)).all()
 assert (p[0,0],p[:,1].max(),p[:,2].min(),p[-1,3])==(0,2,-2,0)
def peaks(x):
 c=x[:,3]
 return np.where((c[1:-1]>c[:-2]) & (c[1:-1]>c[2:]))[0]+1
x=np.vstack((a,b))
assert list(peaks(x))==[10]
for z in [np.vstack((a,blank)),np.vstack((blank,b))]:
 print(((x-z)**2).sum(),peaks(z).tolist())
PY
~~~

~~~text
4.5 []
8.0 [10]
~~~
