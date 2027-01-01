# 两个能全部算完的反例

以下算式在看到真实配对结果后另行复核。只解释原理和局限，不增加经验通过项。[完整推导](../../../../docs/babel/KLINE_OBSERVABILITY.md)

## 独立增量回到同价

固定第二、第五步为零。第一、三、四、六步分别记作 x、y、w、z。若又要求两个中间的开价相等，就有 y+w=0。每根最高为实体上沿加一，最低为下沿减一。逐项穷举结果如下。

|情况|量|同序|反序|平手|净分|
|---|---|---:|---:|---:|---:|
|不筛，81 种|振幅|8|8|65|0|
|同价，27 种|振幅|0|6|21|−2/9|
|不筛，81 种|有符号实体|18|18|45|0|
|同价，27 种|有符号实体|10|2|15|8/27|

在同一条轨迹内筛选同价就足以产生方向相反的两种净分。实际市场的间隔和状态更多，本表不能估计市场数据中有多少出自这种效应。

## 记录里有内容与记录直接表现出关系

两种符号组成四个等概率状态，早段观测 y 为两符号的乘积。对两个环境各取两条独立样本，允许重复，穷举四个样本的 256 种可能。用距离核的交叉差乘记录差的内积，再除以四，所得均值与直接计算两个协方差的内积一致。相同环境下三档 r 分别为 0、$1/\sqrt3$、0.99，均值为 0、1/6、0.49005。若早段 y 取相同常数，三档均为零。若另一环境符号关系相反，均值反号。

## 可复核算式

~~~python
from fractions import Fraction
from itertools import product
from math import sqrt
import numpy as np

def sign(x):
    return (x > 0) - (x < 0)

for f in (abs, lambda x: x):
    for bridge in (False, True):
        a = [sign(f(x)-f(w))*sign(f(y)-f(z))
             for x,y,w,z in product((-1,0,1), repeat=4)
             if not bridge or y+w == 0]
        print([a.count(i) for i in (1,-1,0)], Fraction(sum(a), len(a)))

x = np.array(list(product((-1.,1.),repeat=2)))
y = x.prod(axis=1)
for label in (y, np.ones_like(y), -y):
    for r in (0,1/sqrt(3),.99):
        u = np.column_stack((sqrt((1-r*r)/2)*x,r*y))
        k = (abs(y[:,None])+abs(label)-abs(y[:,None]-label))/2
        def cov(t):
            phi = np.column_stack((t>0,t<0)).astype(float)
            return (u-u.mean(0)).T @ (phi-phi.mean(0))/4
        score = np.mean([((u[i]-u[j]) @ (u[m]-u[n])) *
                         (k[i,m]-k[i,n]-k[j,m]+k[j,n])/4
                         for i,j,m,n in product(range(4), repeat=4)])
        assert np.isclose(score, (cov(y)*cov(label)).sum())
        assert np.isclose(score, (y @ label)/4*r*r/2)
        print(r, score)
~~~
